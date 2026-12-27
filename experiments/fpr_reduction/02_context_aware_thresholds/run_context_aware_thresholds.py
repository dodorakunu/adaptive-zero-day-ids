"""Independent C0-C3 context-aware tier threshold comparison (SDD 9.1 safe)."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from experiments.runners import evaluate_tiered_m05 as ref
from experiments.runners.evaluate_model_adaptation import _clone_store_dir
from src.adaptation.validator import ValidationPolicy
from src.application.adaptive_model_pipeline import AdaptiveModelPipeline
from src.config_loader import DEFAULT_CONFIG_PATH, load_config
from src.ingestion.csv_reader import read_flow_csvs
from src.preprocessing.temporal_features import compute_availability_us
from src.registry.bundle_store import BundleStore
from src.threshold.adaptive_threshold import TieredAdaptationPolicy
from src.threshold.alarm_confirmation import CausalTieredAlarmConfirmer, TieredConfirmationConfig
from src.threshold.calibrator import calibrate_initial_threshold

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "experiments/fpr_reduction/02_context_aware_thresholds/context_aware_threshold_c1_c3.json"
BASE_STORE = ROOT / "experiments/reports/m05_tiered_confirmation/base_bundle_k8_store"
BASE_ID = "bundle-e6-connection-history-log1p"
TIERS = ("red", "orange", "orange_ddos", "yellow", "normal")


def protocol_context(raw_protocol: int) -> str:
    if int(raw_protocol) == 6:
        return "TCP"
    if int(raw_protocol) == 17:
        return "UDP"
    return "UNKNOWN"


def service_context(port: int) -> str:
    p = int(port)
    if p in (20, 21):
        return "ftp"
    if p == 22:
        return "ssh"
    if p == 53:
        return "dns"
    if p in (80, 8080):
        return "http"
    if p == 443:
        return "https"
    return "other"


def context_key(mode: str, protocol: int, port: int) -> str:
    proto, service = protocol_context(protocol), service_context(port)
    if mode == "protocol":
        return f"protocol={proto}"
    if mode == "service":
        return f"service={service}"
    if mode == "protocol_service":
        return f"protocol={proto}|service={service}"
    return "global"


def strictly_ordered(values: tuple[float, float, float]) -> tuple[float, float, float]:
    """Return low, mid, high with strict order and positive finite values."""
    low, mid, high = (max(float(v), 1e-12) for v in values)
    gap = max(1e-12, max(low, mid, high) * 1e-9)
    mid = max(mid, low + gap)
    high = max(high, mid + gap)
    return low, mid, high


def calibration_context_metadata(dataset: Path, splits_dir: Path) -> dict[str, np.ndarray]:
    """Read connection identifiers for normal_calibration only, in causal order."""
    assignments = pd.read_csv(
        splits_dir / "split_assignments.csv.gz",
        usecols=["source", "source_row", "split"],
    )
    assignments = assignments.loc[assignments.split.eq("normal_calibration")].copy()
    collected: list[pd.DataFrame] = []
    columns = {"Timestamp", "Flow Duration", "Source IP", "Destination IP", "Destination Port", "Protocol"}
    for source, frame in read_flow_csvs(dataset, source_names=set(assignments.source.unique()), columns=columns):
        selected = assignments.loc[assignments.source.eq(source)]
        if selected.empty:
            continue
        chosen = frame.iloc[selected.source_row.to_numpy(dtype=np.int64) - 1]
        collected.append(pd.DataFrame({
            "avail_us": compute_availability_us(chosen["Timestamp"], chosen["Flow Duration"]).to_numpy(dtype=np.int64),
            "src_ip": chosen["Source IP"].astype("string").str.strip().to_numpy(),
            "dst_ip": chosen["Destination IP"].astype("string").str.strip().to_numpy(),
            "dst_port": pd.to_numeric(chosen["Destination Port"]).to_numpy(dtype=np.int32),
            "proto": pd.to_numeric(chosen["Protocol"]).to_numpy(dtype=np.int16),
        }))
    if not collected:
        raise ValueError("No normal_calibration connection metadata found")
    frame = pd.concat(collected, ignore_index=True)
    frame = frame.iloc[np.argsort(frame.avail_us.to_numpy(), kind="stable")].reset_index(drop=True)
    return {name: frame[name].to_numpy() for name in frame.columns}


def calibration_thresholds(scores: np.ndarray, keys: np.ndarray, quantiles: dict[str, float], minimum: int):
    global_values = tuple(float(np.quantile(scores, quantiles[k])) for k in ("low", "mid", "high"))
    global_values = strictly_ordered(global_values)
    mapping: dict[str, tuple[float, float, float]] = {}
    counts: dict[str, int] = {}
    fallback: dict[str, int] = {}
    for key in np.unique(keys):
        mask = keys == key
        n = int(mask.sum())
        counts[str(key)] = n
        if n < minimum:
            fallback[str(key)] = n
            continue
        values = tuple(float(np.quantile(scores[mask], quantiles[k])) for k in ("low", "mid", "high"))
        mapping[str(key)] = strictly_ordered(values)
    return global_values, mapping, counts, fallback


class ContextTieredConfirmer(CausalTieredAlarmConfirmer):
    """Select normal-calibrated thresholds by context; scale only via safe global updates."""
    def __init__(self, config, *, mode, thresholds, global_values):
        super().__init__(config)
        self.mode = mode
        self.context_thresholds = thresholds
        self.global_calibration = global_values
        self.row_contexts: list[str] = []
        self.row_thresholds: list[tuple[float, float, float]] = []
        self.row_fallback: list[bool] = []

    def evaluate(self, score, *, timestamp_us, source_ip, dst_ip=None, dst_port=None, protocol=None):
        raw_proto = 0 if protocol is None else int(protocol)
        port = -1 if dst_port is None else int(dst_port)
        key = context_key(self.mode, raw_proto, port)
        base = self.context_thresholds.get(key, self.global_calibration)
        fallback = key not in self.context_thresholds
        original = self.config
        base_global = self.global_calibration
        current_global = (original.tau_low, original.tau_mid, original.tau_high)
        ratios = tuple(current_global[i] / base_global[i] for i in range(3))
        local = strictly_ordered(tuple(base[i] * ratios[i] for i in range(3)))
        self.row_contexts.append(key)
        self.row_thresholds.append(local)
        self.row_fallback.append(fallback)
        self.config = replace(original, tau_low=local[0], tau_mid=local[1], tau_high=local[2])
        try:
            return super().evaluate(score, timestamp_us=timestamp_us, source_ip=source_ip,
                                    dst_ip=dst_ip, dst_port=dst_port, protocol=protocol)
        finally:
            self.config = original


class RssPeak:
    def __init__(self):
        try:
            import psutil
            self.process = psutil.Process()
            self.start = self.process.memory_info().rss
            self.peak = self.start
            self.running = False
            self.thread = None
        except ImportError:
            self.process = None
            self.start = self.peak = None

    def __enter__(self):
        if self.process is not None:
            self.running = True
            def watch():
                while self.running:
                    self.peak = max(self.peak, self.process.memory_info().rss)
                    time.sleep(.02)
            self.thread = threading.Thread(target=watch, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.running = False
        if self.thread is not None:
            self.thread.join()

    def result(self):
        return {"peak_rss_bytes": self.peak, "rss_start_bytes": self.start,
                "peak_rss_delta_bytes": None if self.peak is None else self.peak - self.start,
                "measurement": "psutil RSS sampled every 20 ms" if self.process is not None else "psutil unavailable"}


def _run_streams(name, mode, *, base_config, cal, cal_scores, global_values, group_values, group_counts, fallbacks,
                 prev, prev_labels, refmat, ref_labels, eval_meta, config):
    results = {}
    for split, short, matrix, labels in (("previous_distribution_test", "prev", prev, prev_labels),
                                          ("reference_validation", "ref", refmat, ref_labels)):
        with TemporaryDirectory(prefix=f"ctx_{name}_{short}_") as temp:
            store = _clone_store_dir(BASE_STORE, Path(temp) / "store")
            loaded = store.load_bundle(BASE_ID, device=str(base_config["device"]))
            profile = config["balanced_adaptive_profile"]
            cfg = dict(base_config)
            cfg.update({"model_adaptation": True, "threshold_quantile": .999,
                        "threshold_min_confidence_ratio": profile["min_confidence_ratio"],
                        "threshold_max_anomaly_ratio": profile["max_anomaly_ratio"],
                        "adapt_lr": profile["adapt_lr"], "adapt_max_epochs": profile["adapt_max_epochs"]})
            qspec = {"q_high": .9995, "q_mid": .98, "q_low": .89}
            cal_tier_quantiles = {"high": qspec["q_high"], "mid": qspec["q_mid"], "low": qspec["q_low"]}
            tmeta = calibrate_initial_threshold(cal_scores, model_id=loaded.bundle.model_id,
                quantile=.999, confidence_quantile=.80, valid_from_seq=0, tiered_quantiles=cal_tier_quantiles)
            tid, _, _ = store.save_threshold(tmeta)
            bid = f"{BASE_ID}-{name}"
            store.create_bundle(model_id=loaded.bundle.model_id, preprocessing_id=loaded.bundle.preprocessing_id,
                                threshold_id=tid, valid_from_seq=0, bundle_id=bid)
            loaded = store.activate_bundle(bid, device=str(cfg["device"]))
            common = dict(window_seconds=120, enable_red=True, enable_orange=True, enable_ddos_channel=True,
                enable_yellow=True, mid_min_hits=10, mid_min_ratio=.40, ddos_min_hits=10,
                ddos_min_distinct_sources=3, ddos_min_ratio=.40, low_min_hits=15, low_min_ratio=.95)
            if mode == "global":
                confirmer = CausalTieredAlarmConfirmer(TieredConfirmationConfig.from_calibration_scores(cal_scores, **common, **qspec))
            else:
                # q labels in the frozen config are descriptive; numeric per-group thresholds govern evaluate().
                confirmer = ContextTieredConfirmer(TieredConfirmationConfig(
                    tau_low=global_values[0], tau_mid=global_values[1], tau_high=global_values[2],
                    q_low=.89, q_mid=.98, q_high=.9995, **common), mode=mode,
                    thresholds=group_values, global_values=global_values)
            policy = ValidationPolicy(max_anomaly_ratio=profile["max_anomaly_ratio"],
                                      min_confidence_ratio=profile["min_confidence_ratio"])
            tier_policy = TieredAdaptationPolicy.from_config(cfg, update_mode="median_scaled",
                freeze_on_confirmed_burst=True, enabled=True)
            pipe = AdaptiveModelPipeline(loaded_bundle=loaded, bundle_store=store, config=cfg,
                run_id=f"context-{name}-{short}", policy=policy, threshold_mode="recalibrated",
                confidence_quantile=.80, replay_mix_ratio=profile["replay_mix_ratio"],
                alarm_confirmer=confirmer, freeze_adaptation_on_confirmed_burst=True,
                min_burst_alarms_to_freeze=1, adaptive_tiered_thresholds=True, tiered_policy=tier_policy)
            pipe.seed_replay_anchors(cal)
            started = time.perf_counter()
            with RssPeak() as rss:
                stream = pipe.process_matrix(matrix, batch_size=128, keep_detections=False,
                    timestamps_us=eval_meta[short]["avail_us"], source_ips=eval_meta[short]["src_ip"],
                    dst_ips=eval_meta[short]["dst_ip"], dst_ports=eval_meta[short]["dst_port"],
                    protocols=eval_meta[short]["proto"])
            elapsed = time.perf_counter() - started
            labels_arr = np.asarray(labels, dtype=str)
            truth = labels_arr != "BENIGN"
            pred = np.asarray(stream["decisions"], dtype=bool)
            scores = np.asarray(stream["scores"], dtype=float)
            tiers = np.asarray(stream["alarm_tiers"], dtype=str)
            cm = {"TP": int(np.count_nonzero(pred & truth)), "FP": int(np.count_nonzero(pred & ~truth)),
                  "TN": int(np.count_nonzero(~pred & ~truth)), "FN": int(np.count_nonzero(~pred & truth))}
            precision = float(precision_score(truth, pred, zero_division=0))
            recall = float(recall_score(truth, pred, zero_division=0)) if truth.any() else None
            f1 = float(f1_score(truth, pred, zero_division=0)) if truth.any() else None
            roc = float(roc_auc_score(truth.astype(int), scores)) if truth.any() and (~truth).any() else None
            context_rows = getattr(confirmer, "row_contexts", [])
            context_thresholds = getattr(confirmer, "row_thresholds", [])
            context_fallback = getattr(confirmer, "row_fallback", [])
            if mode != "global" and len(context_rows) != len(labels_arr):
                raise RuntimeError("Context confirmer did not record one threshold decision per record")
            records = pd.DataFrame({"row": np.arange(len(labels_arr)), "label": labels_arr,
                "outcome": np.where(truth, np.where(pred,"TP","FN"), np.where(pred,"FP","TN")),
                "score": scores, "global_threshold": stream["thresholds"], "tier": tiers,
                "protocol": eval_meta[short]["proto"],
                "protocol_context": [protocol_context(int(x)) for x in eval_meta[short]["proto"]],
                "dst_port": eval_meta[short]["dst_port"],
                "service_context": [service_context(int(x)) for x in eval_meta[short]["dst_port"]],
                "context_key": context_rows if mode != "global" else ["global"]*len(labels_arr),
                "context_fallback": context_fallback if mode != "global" else [False]*len(labels_arr)})
            if mode != "global":
                thresholds_arr = np.asarray(context_thresholds)
                records["tau_low"], records["tau_mid"], records["tau_high"] = thresholds_arr.T
            benign_n = int((~truth).sum())
            metrics = {"accuracy": float(accuracy_score(truth,pred)), "precision": precision,
                "recall": recall, "f1_score": f1, "roc_auc": roc,
                "fpr": cm["FP"]/benign_n if benign_n else None,
                "confusion": cm, "ftp_recall": float((pred & (labels_arr=="FTP-PATATOR")).sum() / max(1,(labels_arr=="FTP-PATATOR").sum())) if np.any(labels_arr=="FTP-PATATOR") else None,
                "ssh_recall": float((pred & (labels_arr=="SSH-PATATOR")).sum() / max(1,(labels_arr=="SSH-PATATOR").sum())) if np.any(labels_arr=="SSH-PATATOR") else None,
                "tier_counts": records.groupby(["tier","outcome"]).size().unstack(fill_value=0).to_dict(),
                "runtime_seconds": elapsed, "latency_ms_per_record": elapsed*1000/len(labels_arr),
                "memory": rss.result(), "drift_events": len(stream["drift_events"]),
                "model_activations": pipe.total_activations, "model_rejections": pipe.total_rejections,
                "burst_freezes": pipe.total_burst_freezes, "tier_threshold_updates": pipe.total_tiered_updates,
                "tier_threshold_skips": pipe.total_tiered_skips,
                "threshold_history": confirmer.threshold_history,
                "pipeline_summary": pipe.summary()}
            if mode != "global":
                metrics["calibration_group_counts"] = group_counts
                metrics["calibration_fallback_group_counts"] = fallbacks
                metrics["evaluation_fallback_records"] = int(records.context_fallback.sum())
                metrics["context_threshold_min_max"] = {k: [float(v[i]) for v in group_values.values()] for i,k in enumerate(("tau_low","tau_mid","tau_high"))}
            # Protocol=0 is the raw encoding of the model's UNKNOWN category, not a forced normal path.
            unknown = records.protocol_context.eq("UNKNOWN")
            zero = records.protocol.eq(0)
            metrics["unknown_encoding"] = {"unknown_records": int(unknown.sum()),
                "protocol_zero_records": int(zero.sum()),
                "protocol_zero_predicted_anomaly": int(records.loc[zero,"outcome"].isin(["FP","TP"]).sum()),
                "protocol_zero_context": "protocol=UNKNOWN" if mode == "protocol" or mode == "protocol_service" else None,
                "note": "All non-TCP/UDP raw protocols map to the UNKNOWN context; protocol 0 is explicitly counted and evaluated."}
            results[split] = (metrics, records)
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--dataset",type=Path,default=ROOT/ref.DEFAULT_DATASET)
    parser.add_argument("--splits",type=Path,default=ROOT/ref.DEFAULT_SPLITS)
    parser.add_argument("--matrices",type=Path,default=ROOT/ref.DEFAULT_MATRICES)
    parser.add_argument("--prep",type=Path,default=ROOT/ref.DEFAULT_PREP_JSON)
    parser.add_argument("--metadata",type=Path,default=ROOT/ref.DEFAULT_METADATA)
    args=parser.parse_args()
    config=json.loads(args.config.read_text(encoding="utf-8"))
    out=args.output_dir or ROOT/config["output_dir"]
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty; choose a new --output-dir: {out}")
    out.mkdir(parents=True,exist_ok=True)
    allowed={"normal_training","normal_validation","normal_calibration","previous_distribution_test","reference_validation"}
    if set(config["evaluation_splits"]+[config["calibration_split"]]) - allowed or set(config["sealed_splits"]) != {"adaptation_stream","final_test"}:
        raise ValueError("Split policy violation")
    _,train,val,cal,prev,refmat,ref_labels=ref.ensure_unsealed_matrices(matrices_path=args.matrices,
        prep_json_path=args.prep,dataset=args.dataset,splits_dir=args.splits,base_store=BASE_STORE,base_bundle_id=BASE_ID)
    eval_meta=ref.ensure_eval_metadata(metadata_path=args.metadata,dataset=args.dataset,splits_dir=args.splits,
        expected_ref_labels=ref_labels,expected_prev_len=len(prev))
    cal_meta=calibration_context_metadata(args.dataset,args.splits)
    if len(cal_meta["proto"]) != len(cal):
        raise ValueError(f"Calibration metadata/matrix mismatch: {len(cal_meta['proto'])} vs {len(cal)}")
    base_cfg=load_config(DEFAULT_CONFIG_PATH)
    base=BundleStore(BASE_STORE).load_bundle(BASE_ID,device="cpu")
    cal_scores=base.scorer.score_batch(cal,batch_size=1024)
    labels_by_split={"previous_distribution_test":np.full(len(prev),"BENIGN",dtype="<U32"),
                     "reference_validation":np.asarray(ref_labels,dtype=str)}
    modes={"C0":"global","C1":"protocol","C2":"service","C3":"protocol_service"}
    all_metrics={}
    for name,mode in modes.items():
        if mode=="global":
            global_values,mapping,counts,fallbacks=calibration_thresholds(cal_scores,np.full(len(cal),"global"),
                config["tier_quantiles"],int(config["minimum_calibration_group_records"]))
        else:
            keys=np.asarray([context_key(mode,int(p),int(port)) for p,port in zip(cal_meta["proto"],cal_meta["dst_port"])])
            global_values,mapping,counts,fallbacks=calibration_thresholds(cal_scores,keys,config["tier_quantiles"],
                int(config["minimum_calibration_group_records"]))
        result=_run_streams(name,mode,base_config=base_cfg,cal=cal,cal_scores=cal_scores,
            global_values=global_values,group_values=mapping,group_counts=counts,fallbacks=fallbacks,
            prev=prev,prev_labels=labels_by_split["previous_distribution_test"],refmat=refmat,
            ref_labels=labels_by_split["reference_validation"],eval_meta=eval_meta,config=config)
        all_metrics[name]={}
        for split,(metrics,records) in result.items():
            all_metrics[name][split]=metrics
            records.to_csv(out/f"records_{name}_{split}.csv.gz",index=False,compression="gzip")
            for group_col in ("protocol_context","service_context","context_key"):
                grouped=records.groupby([group_col,"outcome"]).size().unstack(fill_value=0)
                for label in ("FP","TN","TP","FN"):
                    if label not in grouped: grouped[label]=0
                grouped["fpr"]=grouped.FP/(grouped.FP+grouped.TN).replace(0,np.nan)
                grouped["precision"]=grouped.TP/(grouped.TP+grouped.FP).replace(0,np.nan)
                grouped.reset_index().to_csv(out/f"groups_{name}_{split}_{group_col}.csv",index=False)
            print(f"{name}/{split}: FP={metrics['confusion']['FP']} TP={metrics['confusion']['TP']} "
                  f"FPR={metrics['fpr']:.6%} recall={metrics['recall']} "
                  f"latency={metrics['latency_ms_per_record']:.4f}ms/record",flush=True)
        del result
    summary={"created_at":datetime.now(timezone.utc).isoformat(),
        "data_policy":"normal_calibration only for context thresholds; evaluation uses previous_distribution_test and reference_validation; adaptation_stream and final_test sealed.",
        "threshold_selection_split":"normal_calibration", "minimum_group_records":config["minimum_calibration_group_records"],
        "protocol_zero_maps_to":"UNKNOWN and remains scored/evaluated", "scenarios":all_metrics}
    (out/"summary.json").write_text(json.dumps(summary,indent=2,default=lambda x: x.item() if isinstance(x,np.generic) else str(x)),encoding="utf-8")
    print(f"Wrote C0-C3 context experiment to {out}")


if __name__=="__main__":
    main()
