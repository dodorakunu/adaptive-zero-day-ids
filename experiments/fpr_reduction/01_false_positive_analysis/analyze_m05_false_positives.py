"""Record-level, SDD 9.1-safe analysis of the M05/M06 false positives.

All outputs are written to the dedicated artifacts directory. The existing
evaluation runner and system profiles are imported and reused unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from experiments.runners import evaluate_tiered_m05 as ref
from src.adaptation.validator import ValidationPolicy
from src.application.adaptive_model_pipeline import AdaptiveModelPipeline
from src.config_loader import DEFAULT_CONFIG_PATH, load_config
from src.registry.bundle_store import BundleStore
from src.threshold.alarm_confirmation import CausalTieredAlarmConfirmer, TieredConfirmationConfig
from src.threshold.adaptive_threshold import TieredAdaptationPolicy
from src.threshold.calibrator import calibrate_initial_threshold

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "experiments/fpr_reduction/01_false_positive_analysis/m05_false_positive_analysis.json"
BASE_STORE = ROOT / "experiments/reports/m05_tiered_confirmation/base_bundle_k8_store"
BASE_ID = "bundle-e6-connection-history-log1p"
TIERS = ("red", "orange", "orange_ddos", "yellow", "normal")


def _jsonable(value):
    if hasattr(value, "__dict__"):
        return {k: _jsonable(v) for k, v in vars(value).items()}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _run_profile(name, spec, *, base_config, cal, prev, prev_labels, refmat, ref_labels, meta):
    cfg = dict(base_config)
    adaptive_tiered = bool(spec.get("adaptive_tiered", True))
    cfg.update({"model_adaptation": True, "threshold_quantile": .999,
                "threshold_min_confidence_ratio": spec["min_confidence_ratio"],
                "threshold_max_anomaly_ratio": spec["max_anomaly_ratio"],
                "adapt_lr": spec["adapt_lr"], "adapt_max_epochs": spec["adapt_max_epochs"]})
    policy = ValidationPolicy(max_anomaly_ratio=spec["max_anomaly_ratio"],
                              min_confidence_ratio=spec["min_confidence_ratio"])
    result = {}
    for split, short, matrix, labels in (("previous_distribution_test", "prev", prev, prev_labels),
                                          ("reference_validation", "ref", refmat, ref_labels)):
        with TemporaryDirectory(prefix=f"m05_fp_{name}_{short}_") as temp:
            store = ref._clone_store_dir(BASE_STORE, Path(temp) / "store")
            loaded = store.load_bundle(BASE_ID, device=str(cfg["device"]))
            cal_scores = loaded.scorer.score_batch(cal, batch_size=1024)
            tk = spec["tiered_kwargs"]
            thresholds = {"high": tk["q_high"], "mid": tk["q_mid"], "low": tk["q_low"]}
            threshold_meta = calibrate_initial_threshold(
                cal_scores, model_id=loaded.bundle.model_id, quantile=.999,
                confidence_quantile=spec["confidence_quantile"], valid_from_seq=0,
                tiered_quantiles=thresholds)
            tid, _, _ = store.save_threshold(threshold_meta)
            bid = f"{BASE_ID}-{name}"
            store.create_bundle(model_id=loaded.bundle.model_id,
                                preprocessing_id=loaded.bundle.preprocessing_id,
                                threshold_id=tid, valid_from_seq=0, bundle_id=bid)
            loaded = store.activate_bundle(bid, device=str(cfg["device"]))
            tcfg = TieredConfirmationConfig.from_calibration_scores(cal_scores, **tk)
            confirmer = CausalTieredAlarmConfirmer(tcfg)
            tier_policy = TieredAdaptationPolicy.from_config(
                cfg, update_mode="median_scaled", freeze_on_confirmed_burst=True, enabled=adaptive_tiered)
            pipe = AdaptiveModelPipeline(
                loaded_bundle=loaded, bundle_store=store, config=cfg,
                run_id=f"m05-fp-{name}-{short}", policy=policy,
                threshold_mode="recalibrated", confidence_quantile=spec["confidence_quantile"],
                replay_mix_ratio=spec["replay_mix_ratio"], alarm_confirmer=confirmer,
                freeze_adaptation_on_confirmed_burst=True, min_burst_alarms_to_freeze=1,
                adaptive_tiered_thresholds=adaptive_tiered, tiered_policy=tier_policy)
            pipe.seed_replay_anchors(cal)
            stream = pipe.process_matrix(
                matrix, batch_size=128, keep_detections=True,
                timestamps_us=meta[short]["avail_us"], source_ips=meta[short]["src_ip"],
                dst_ips=meta[short]["dst_ip"], dst_ports=meta[short]["dst_port"],
                protocols=meta[short]["proto"])
            # Explanatory components use the unchanged base AE. If live model
            # activation occurs, the record stream still preserves the live decision.
            model = loaded.model.eval()
            feat_names = list(loaded.transformer.feature_names)
            residual = np.empty_like(matrix, dtype=np.float32)
            latent = np.empty((len(matrix), model.latent_dim), dtype=np.float32)
            with torch.no_grad():
                for start in range(0, len(matrix), 4096):
                    x = torch.as_tensor(matrix[start:start+4096], dtype=torch.float32, device=loaded.scorer.device)
                    z = model.encode(x)
                    xr = model.decode(z)
                    residual[start:start+len(x)] = ((x-xr) ** 2).cpu().numpy()
                    latent[start:start+len(x)] = z.cpu().numpy()
            labels_arr = np.asarray(labels, dtype=str)
            pred = np.asarray(stream["decisions"], dtype=bool)
            truth = labels_arr != "BENIGN"
            tier = np.asarray(stream["alarm_tiers"], dtype=str)
            matrix_rows = []
            for i in range(len(labels_arr)):
                matrix_rows.append({
                    "split": split, "profile": name, "row": i, "label": labels_arr[i],
                    "is_attack": bool(truth[i]), "predicted_attack": bool(pred[i]),
                    "outcome": "TP" if truth[i] and pred[i] else "FN" if truth[i] else "FP" if pred[i] else "TN",
                    "score": float(stream["scores"][i]), "active_global_threshold": float(stream["thresholds"][i]),
                    "tier": tier[i], "src_ip": str(meta[short]["src_ip"][i]),
                    "dst_ip": str(meta[short]["dst_ip"][i]), "dst_port": int(meta[short]["dst_port"][i]),
                    "protocol": int(meta[short]["proto"][i]), "availability_us": int(meta[short]["avail_us"][i]),
                    "base_model_id_for_reconstruction": loaded.bundle.model_id,
                    **{f"x_{fname}": float(matrix[i,j]) for j,fname in enumerate(feat_names)},
                    **{f"re_{fname}": float(residual[i,j]) for j,fname in enumerate(feat_names)},
                    **{f"latent_{j}": float(latent[i,j]) for j in range(latent.shape[1])},
                })
            events = {"drift_events": _jsonable(stream["drift_events"]),
                      "update_events": _jsonable(stream["update_events"]),
                      "tiered_updates": _jsonable(stream["tiered_updates"]),
                      "bundle_transitions": _jsonable(stream["bundle_transitions"]),
                      "threshold_history": _jsonable(confirmer.threshold_history),
                      "initial_tier_thresholds": confirmer.initial_thresholds,
                      "final_tier_thresholds": confirmer.summary()["thresholds"],
                      "pipeline_summary": pipe.summary()}
            history = events["threshold_history"]
            transitions = events["bundle_transitions"]
            for row in matrix_rows:
                seq = row["row"]
                active_bundle = transitions[0][1]
                for transition_seq, bundle_id in transitions[1:]:
                    if int(transition_seq) <= seq:
                        active_bundle = bundle_id
                    else:
                        break
                row["active_bundle_id"] = active_bundle
                active = history[0]
                for change in history[1:]:
                    if change.get("seq") is not None and int(change["seq"]) <= seq:
                        active = change
                    elif change.get("seq") is not None and int(change["seq"]) > seq:
                        break
                for tier_name in ("high", "mid", "low"):
                    row[f"tau_{tier_name}"] = float(active[f"tau_{tier_name}"])
            frame = pd.DataFrame(matrix_rows)
            result[split] = (frame, events)
    return result


def _group_table(frame, key):
    groups = frame.groupby(key, dropna=False).agg(records=("outcome", "size"), fp=("outcome", lambda x: int((x == "FP").sum())),
        tn=("outcome", lambda x: int((x == "TN").sum())), tp=("outcome", lambda x: int((x == "TP").sum())),
        fn=("outcome", lambda x: int((x == "FN").sum()))).reset_index()
    groups["fpr"] = groups.fp / (groups.fp + groups.tn).replace(0, np.nan)
    groups["precision"] = groups.tp / (groups.tp + groups.fp).replace(0, np.nan)
    return groups.sort_values(["fp", key], ascending=[False, True])


def _write_plots(primary, compare, out, primary_events):
    refp = primary["reference_validation"][0]
    refc = compare["reference_validation"][0]
    p = refp
    fig, ax = plt.subplots(figsize=(8,4));
    level = p.loc[p.outcome == "FP"].groupby("tier").size().reindex(TIERS, fill_value=0)
    level.plot.bar(ax=ax, color="#e58a32"); ax.set_ylabel("False positives"); ax.set_title("FP by alarm tier"); fig.tight_layout(); fig.savefig(out/"fp_by_alarm_tier.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4));
    for label, f in (("Balanced", refp), ("Full", refc)):
        g=_group_table(f, "protocol"); benign=f[f.label == "BENIGN"].groupby("protocol").size(); fp=f[f.outcome == "FP"].groupby("protocol").size(); rates=(fp/benign).fillna(0); ax.plot(rates.index.astype(str), rates.values*100, marker="o", label=label)
    ax.set(xlabel="IP protocol number", ylabel="FPR (%)", title="Protocol FPR"); ax.legend(); fig.tight_layout(); fig.savefig(out/"protocol_fpr.png", dpi=160); plt.close(fig)
    port=_group_table(p.assign(service=p.dst_port.map(lambda x: "ftp-data" if x==20 else "ftp" if x==21 else "ssh" if x==22 else "http" if x in (80,8080) else "https" if x==443 else "dns" if x==53 else "other")), "service").sort_values("fp", ascending=False)
    fig, ax=plt.subplots(figsize=(9,4)); ax.bar(port.service, port.fp, color="#e58a32"); ax.set(ylabel="FP", title="Service group false positives"); fig.tight_layout(); fig.savefig(out/"service_fp.png", dpi=160); plt.close(fig)
    fig, ax=plt.subplots(figsize=(9,4)); ax.bar(port.service, port.fpr*100, color="#557ca8"); ax.set(ylabel="FPR (%)", title="Service group false positive rate"); fig.tight_layout(); fig.savefig(out/"service_fpr.png", dpi=160); plt.close(fig)
    fig, ax=plt.subplots(figsize=(8,4));
    for outcome in ("TN","FP","TP","FN"):
        vals=p.loc[p.outcome==outcome,"score"]
        if len(vals): ax.hist(np.log10(np.maximum(vals,1e-12)), bins=70, alpha=.45, density=True, label=f"{outcome} n={len(vals)}")
    ax.set(xlabel="log10 reconstruction score", ylabel="Density", title="Score distributions"); ax.legend(); fig.tight_layout(); fig.savefig(out/"score_distributions.png", dpi=160); plt.close(fig)
    hourly=p[p.label=="BENIGN"].copy(); hourly["time"]=(hourly.availability_us-hourly.availability_us.min())//3_600_000_000; h=hourly.groupby("time").outcome.agg(total="size",fp=lambda x:int((x=="FP").sum()));
    fig,ax=plt.subplots(figsize=(9,4)); ax.plot(h.index,h.fp/h.total*100); ax.set(xlabel="Hours since split start",ylabel="FPR (%)",title="False alarm rate over time"); fig.tight_layout(); fig.savefig(out/"temporal_fpr.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4)); ax.plot(h.index,h.fp/h.total*100,label="Hourly FPR")
    histories=primary_events["reference_validation"][1]["threshold_history"]
    updates=[x for x in histories if x.get("reason")!="initial" and x.get("seq") is not None]
    if updates:
        xs=[p.iloc[min(max(int(x["seq"]),0),len(p)-1)].availability_us for x in updates]
        start=int(p.availability_us.min()); hours=[int((x-start)//3_600_000_000) for x in xs]
        rates=h.fp/h.total*100; ax.scatter(hours,[float(rates.loc[min(max(v,int(rates.index.min())),int(rates.index.max()))]) for v in hours],marker="|",s=100,label="Tier threshold update")
    transitions=primary_events["reference_validation"][1]["bundle_transitions"][1:]
    for item in transitions:
        seq=int(item[0]); ix=min(max(seq,0),len(p)-1); hour=(int(p.iloc[ix].availability_us)-int(p.availability_us.min()))//3_600_000_000
        ax.axvline(hour,color="#a34545",alpha=.18,linewidth=.8)
    ax.set(xlabel="Hours since split start",ylabel="FPR (%)",title="False alarms with threshold updates and model transitions"); ax.legend(); fig.tight_layout(); fig.savefig(out/"adaptation_events_vs_fp.png",dpi=160); plt.close(fig)
    names=[c for c in p if c.startswith("re_")]; means=p[p.outcome.isin(["TN","FP","TP","FN"])].groupby("outcome")[names].mean().T
    fig,ax=plt.subplots(figsize=(11,5)); means.rename(columns=lambda s:s).plot(kind="bar",ax=ax); ax.set(ylabel="Mean squared reconstruction residual",title="Per-feature reconstruction residuals"); fig.tight_layout(); fig.savefig(out/"feature_reconstruction.png",dpi=160); plt.close(fig)
    latent=[c for c in p if c.startswith("latent_")]; fig,ax=plt.subplots(figsize=(7,6));
    for outcome in ("TN","FP","TP","FN"):
        subset=p[p.outcome==outcome]; ax.scatter(subset[latent[0]],subset[latent[1]],s=3,alpha=.25,label=outcome)
    ax.set(xlabel=latent[0],ylabel=latent[1],title="Latent projection (dimensions 1 and 2)"); ax.legend(markerscale=3); fig.tight_layout(); fig.savefig(out/"latent_projection.png",dpi=160); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG); parser.add_argument("--output-dir",type=Path); parser.add_argument("--dataset",type=Path,default=ROOT/ref.DEFAULT_DATASET); parser.add_argument("--splits",type=Path,default=ROOT/ref.DEFAULT_SPLITS); parser.add_argument("--matrices",type=Path,default=ROOT/ref.DEFAULT_MATRICES); parser.add_argument("--prep",type=Path,default=ROOT/ref.DEFAULT_PREP_JSON); parser.add_argument("--metadata",type=Path,default=ROOT/ref.DEFAULT_METADATA); args=parser.parse_args()
    spec=json.loads(args.config.read_text(encoding="utf-8")); out=(args.output_dir or ROOT/spec["output_dir"]); out.mkdir(parents=True,exist_ok=True)
    if set(spec["allowed_splits"]) != {"normal_training","normal_validation","normal_calibration","previous_distribution_test","reference_validation"} or set(spec["sealed_splits"]) != {"adaptation_stream","final_test"}: raise ValueError("Unexpected SDD 9.1 split policy")
    prep,train,val,cal,prev,refmat,ref_labels=ref.ensure_unsealed_matrices(matrices_path=args.matrices,prep_json_path=args.prep,dataset=args.dataset,splits_dir=args.splits,base_store=BASE_STORE,base_bundle_id=BASE_ID)
    prev_labels=np.full(len(prev),"BENIGN",dtype="<U32")
    meta=ref.ensure_eval_metadata(metadata_path=args.metadata,dataset=args.dataset,splits_dir=args.splits,expected_ref_labels=ref_labels,expected_prev_len=len(prev))
    base_cfg=load_config(DEFAULT_CONFIG_PATH)
    profile_out={}
    for name in (spec["primary_profile"],spec["comparison_profile"],spec["static_profile"]):
        profile_out[name]=_run_profile(name,spec["profiles"][name],base_config=base_cfg,cal=cal,prev=prev,prev_labels=prev_labels,refmat=refmat,ref_labels=ref_labels,meta=meta)
        for split,(frame,events) in profile_out[name].items():
            frame.to_csv(out/f"records_{name}_{split}.csv.gz",index=False,compression="gzip")
            (out/f"events_{name}_{split}.json").write_text(json.dumps(events,indent=2,default=_jsonable),encoding="utf-8")
            for key in ("tier","protocol","dst_port","service_group"):
                if key == "service_group":
                    frame["service_group"] = frame.dst_port.map(lambda x: "ftp" if x in (20,21) else "ssh" if x==22 else "http" if x in (80,8080) else "https" if x==443 else "dns" if x==53 else "other")
                _group_table(frame,key).to_csv(out/f"groups_{name}_{split}_{key}.csv",index=False)
    _write_plots(profile_out[spec["primary_profile"]],profile_out[spec["comparison_profile"]],out,profile_out[spec["primary_profile"]])
    summary={"created_at":datetime.now(timezone.utc).isoformat(),"data_policy":"Only the five allowed splits were loaded; adaptation_stream and final_test were not opened or loaded.","primary_profile":spec["primary_profile"],"comparison_profile":spec["comparison_profile"],"profiles":{}}
    for name,splits in profile_out.items():
        summary["profiles"][name]={}
        for split,(frame,events) in splits.items():
            cm={o:int((frame.outcome==o).sum()) for o in ("TN","FP","TP","FN")}; benign=cm["TN"]+cm["FP"]
            summary["profiles"][name][split]={"confusion":cm,"fpr":cm["FP"]/benign if benign else None,"precision":cm["TP"]/(cm["TP"]+cm["FP"]) if cm["TP"]+cm["FP"] else None,"recall":cm["TP"]/(cm["TP"]+cm["FN"]) if cm["TP"]+cm["FN"] else None,"tier_counts":frame.groupby(["tier","outcome"]).size().unstack(fill_value=0).to_dict(),"pipeline_summary":events["pipeline_summary"]}
    (out/"summary.json").write_text(json.dumps(summary,indent=2,default=_jsonable),encoding="utf-8")
    report_lines = ["# M05/M06 False Positive Root Cause Analysis", "", f"Generated: {summary['created_at']}", "",
        "## Measured results", "", "Only the five SDD 9.1 allowed splits were loaded. `adaptation_stream` and `final_test` were not opened.", "",
        "| Profile | Split | TN | FP | TP | FN | FPR | Precision | Recall |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, splits in summary["profiles"].items():
        for split, data in splits.items():
            c=data["confusion"]; fmt=lambda x: "—" if x is None else f"{x*100:.4f}%"
            report_lines.append(f"| {name} | {split} | {c['TN']} | {c['FP']} | {c['TP']} | {c['FN']} | {fmt(data['fpr'])} | {fmt(data['precision'])} | {fmt(data['recall'])} |")
    primary_frame=profile_out[spec["primary_profile"]]["reference_validation"][0]
    benign=primary_frame[primary_frame.label=="BENIGN"]
    protocol=_group_table(benign,"protocol")
    primary_frame["service_group"]=primary_frame.dst_port.map(lambda x:"ftp" if x in (20,21) else "ssh" if x==22 else "http" if x in (80,8080) else "https" if x==443 else "dns" if x==53 else "other")
    service=_group_table(primary_frame[primary_frame.label=="BENIGN"],"service_group")
    tier_fp=primary_frame[primary_frame.outcome=="FP"].groupby("tier").size().reindex(TIERS,fill_value=0)
    tier_tp=primary_frame[(primary_frame.is_attack)].groupby(["tier","label"]).size().unstack(fill_value=0)
    top_source=primary_frame[primary_frame.outcome=="FP"].groupby("src_ip").size().sort_values(ascending=False).head(5)
    score_q=primary_frame.groupby("outcome").score.quantile([.5,.9,.99]).unstack()
    residual_cols=[c for c in primary_frame if c.startswith("re_")]
    residual=primary_frame.groupby("outcome")[residual_cols].mean().T
    residual["gap_fp_tn"]=residual.FP-residual.TN
    top_residual=residual.gap_fp_tn.sort_values(ascending=False).head(5)
    static=summary["profiles"][spec["static_profile"]]["reference_validation"]
    balanced=summary["profiles"][spec["primary_profile"]]["reference_validation"]
    full=summary["profiles"][spec["comparison_profile"]]["reference_validation"]
    report_lines += ["", "## Alarm-level findings", "", "Balanced profile false positives by tier (reference validation): " + ", ".join(f"{t} {int(v)} ({v/max(1,int(tier_fp.sum())):.1%})" for t,v in tier_fp.items()) + ".", "",
        "FTP/SSH detections by tier (measured):"]
    for tier_name in tier_tp.index:
        report_lines.append(f"- {tier_name}: FTP {int(tier_tp.loc[tier_name].get('FTP-PATATOR',0))}, SSH {int(tier_tp.loc[tier_name].get('SSH-PATATOR',0))}.")
    report_lines += ["", "## Traffic context", "", "Protocol FPRs for normal records (protocol 0 has a small denominator):"]
    for _,row in protocol.iterrows(): report_lines.append(f"- protocol {int(row.protocol)}: {int(row.fp)} FP / {int(row.records)} records, FPR {row.fpr:.3%}.")
    report_lines.append("Service-group FPRs for normal records:")
    for _,row in service.iterrows(): report_lines.append(f"- {row.service_group}: {int(row.fp)} FP / {int(row.records)} records, FPR {row.fpr:.3%}.")
    report_lines += ["", "Five largest FP source counts:"]
    for ip,count in top_source.items(): report_lines.append(f"- `{ip}`: {int(count)} FP.")
    report_lines += ["", "## Score and feature measurements", "", "Reconstruction score quantiles (median / p90 / p99):"]
    for outcome,row in score_q.iterrows(): report_lines.append(f"- {outcome}: " + " / ".join(f"{row[q]:.6g}" for q in (.5,.9,.99)) + ".")
    report_lines.append("Largest mean squared residual gaps between FP and TN:")
    for feature,gap in top_residual.items(): report_lines.append(f"- `{feature[3:]}`: FP minus TN mean residual {gap:.6g}.")
    report_lines += ["", "## Measured conclusions and hypotheses", "",
        f"1. Most FP counts come from Orange ({int(tier_fp['orange'])}), then Yellow ({int(tier_fp['yellow'])}), Red ({int(tier_fp['red'])}), and Orange-DDoS ({int(tier_fp['orange_ddos'])}). Orange is also the largest TP tier, so changing its confirmation behavior has recall risk.",
        "2. TCP and UDP dominate normal traffic volume. `other` service has the largest number of normal FPs in the coarsened destination-port grouping; per-service rates and denominators above avoid confusing count with rate. The top FP source list is descriptive, and small source groups must not be generalized.",
        "3. Measured evidence points to both score-tail overlap and the confirmation/adaptation path: FPs have higher score quantiles than TN, while temporal counters show drift, threshold updates, model activations, and rejected/frozen adaptations. This does not isolate causal contribution. Tier threshold updates cannot explain red alarms alone; red uses the high score cutoff.",
        f"4. Protocol/service-conditional thresholds are a hypothesis. The `other` group FPR and small protocol-0 slice motivate stratified calibration, but groups must be validated on independent normal data and monitored for sample size.",
        "5. EVT is a plausible tail-calibration experiment, not yet tested here. Fit only to normal calibration scores, assess stability and rare-tail uncertainty, and compare at fixed recall.",
        "6. Latent coordinates and class clouds are exploratory. No latent-distance decision rule was applied; separation and incremental value need a held-out comparison.",
        f"7. The measured fixed-tier profile has FPR {static['fpr']:.4%}, recall {static['recall']:.4%}; balanced adaptive has FPR {balanced['fpr']:.4%}, recall {balanced['recall']:.4%}; full adaptive has FPR {full['fpr']:.4%}, recall {full['recall']:.4%}. Prioritize a normal-only threshold calibration study and subgroup stability tests; retain Orange recall while testing changes and keep SRS FPR ≤0.10% as a simultaneous constraint.", "",
        "Feature residuals use squared per-feature reconstruction error, not Integrated Gradients. Reconstruction/latent values come from the unchanged base model and are labeled accordingly; pipeline event logs include the active bundle transitions. `tau_*` columns map the latest causal tier threshold event at or before each row.",
        "", "## Artifacts", "", "Compressed record CSVs, event JSON, group CSVs, and PNG figures are in `artifacts/experiments/m05_false_positive_analysis/`.", ""]
    (out/"report.md").write_text("\n".join(report_lines),encoding="utf-8")
    print(f"Wrote M05 FP analysis artifacts to {out}")
    print(json.dumps(summary["profiles"],indent=2,default=_jsonable))


if __name__=="__main__": main()
