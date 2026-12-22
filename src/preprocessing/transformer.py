"""Fit and apply versioned M02 preprocessing parameters to produce FeatureVector objects."""

from collections import Counter
from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.contracts import FeatureVector, TrafficRecord

from src.ingestion.feature_mapper import (
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    SCHEMA_VERSION,
    EXTENDED_NUMERIC_COLUMNS,
    EXTENDED_WINDOW_NUMERIC_COLUMNS,
    feature_columns_for_profile,
)

from src.preprocessing.cleaner import (
    PROTOCOL_NUMBERS,
    clean_features,
)

from src.preprocessing.scaler import fit_numeric_parameters

from src.preprocessing.derived_features import (
    DERIVED_FEATURE_NAMES,
    SUPPORTED_FEATURE_PROFILES,
    apply_feature_profile,
)

from src.preprocessing.temporal_features import (
    TEMPORAL_FEATURE_NAMES,
)


ARTIFACT_VERSION = 1

UNKNOWN_CATEGORY = "UNKNOWN"

SUPPORTED_NUMERIC_TRANSFORMS = (
    "identity",
    "log1p",
)


def apply_numeric_transform(values, method):
    """Apply the selected numeric feature transformation."""

    if method == "identity":
        return values

    if method == "log1p":

        if np.any(values < 0):
            raise ValueError(
                "Log1p requires non-negative values"
            )

        return np.log1p(values)

    raise ValueError(
        f"Unsupported numeric transform: {method}"
    )


def data_dictionary_sha256(
    feature_profile: str = "baseline",
) -> str:
    """Return a profile-aware traffic dictionary digest."""

    payload = {
        "schema_version": SCHEMA_VERSION,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_columns": NUMERIC_COLUMNS,
        "protocol_numbers": {
            str(code): name
            for code, name in sorted(
                PROTOCOL_NUMBERS.items()
            )
        },
    }

    if feature_profile in (
        "extended_v1",
        "extended_window_v1",
    ):

        payload["feature_profile"] = feature_profile

        payload["extended_feature_columns"] = (
            feature_columns_for_profile(
                feature_profile
            )
        )

        payload["extended_cleaning_policy"] = (
            "negative_to_missing_v1"
        )

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return sha256(encoded).hexdigest()


def _preprocessing_id(
    core_parameters: Mapping[str, Any],
) -> str:
    """Return a deterministic preprocessing identifier."""

    encoded = json.dumps(
        core_parameters,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return f"prep-{sha256(encoded).hexdigest()[:12]}"


def _encode_protocol_matrix(
    protocols: Sequence[str],
    categories: Sequence[str],
) -> NDArray[np.float32]:

    index_by_category = {
        category: index
        for index, category in enumerate(categories)
    }

    unknown_index = index_by_category[
        UNKNOWN_CATEGORY
    ]

    encoded = np.zeros(
        (len(protocols), len(categories)),
        dtype=np.float32,
    )

    for row_index, value in enumerate(protocols):

        encoded[
            row_index,
            index_by_category.get(
                value,
                unknown_index,
            )
        ] = 1.0

    return encoded


def fit_preprocessing_from_cleaned(
    numeric_matrix: NDArray[np.float64],
    protocols: Sequence[str],
    numeric_names: tuple[str, ...] = tuple(
        NUMERIC_COLUMNS.values()
    ),
    *,
    numeric_transform: str = "identity",
    feature_profile: str = "baseline",
) -> dict[str, Any]:
    """Fit numeric imputation/scaling, protocol mapping, and XAI reference medians."""

    if feature_profile not in SUPPORTED_FEATURE_PROFILES:

        raise ValueError(
            f"Unsupported feature profile: {feature_profile}"
        )

    if len(protocols) != len(numeric_matrix):

        raise ValueError(
            "Protocol sequence length must match numeric matrix rows"
        )

    numeric_matrix = apply_numeric_transform(
        numeric_matrix,
        numeric_transform,
    )

    fitted_numeric, dropped_numeric = (
        fit_numeric_parameters(
            numeric_matrix,
            numeric_names,
        )
    )

    numeric_feature_order = list(
        fitted_numeric
    )

    observed_protocols = sorted({
        value
        for value in protocols
        if value and value != UNKNOWN_CATEGORY
    })

    categories = [
        *observed_protocols,
        UNKNOWN_CATEGORY,
    ]

    encoded_protocol_names = [
        f"protocol={category}"
        for category in categories
    ]

    categorical_parameters = {
        "protocol": {
            "categories": categories,
            "unknown_category": UNKNOWN_CATEGORY,
            "encoded_features": encoded_protocol_names,
        }
    }

    feature_order = [
        *numeric_feature_order,
        *encoded_protocol_names,
    ]

    feature_groups = {
        **{
            name: [name]
            for name in numeric_feature_order
        },
        "protocol": encoded_protocol_names,
    }

    # Build the transformed training matrix to derive
    # the SDD 4.6 median baseline vector b.

    name_to_col = {
        name: idx
        for idx, name in enumerate(
            numeric_names
        )
    }

    transformed_numeric = np.empty(
        (
            len(numeric_matrix),
            len(numeric_feature_order),
        ),
        dtype=np.float32,
    )

    for out_idx, name in enumerate(
        numeric_feature_order
    ):

        col = numeric_matrix[
            :, name_to_col[name]
        ]

        stats = fitted_numeric[name]

        imputed = np.where(
            np.isnan(col),
            stats["median"],
            col,
        )

        transformed_numeric[:, out_idx] = (
            (imputed - stats["mean"])
            / stats["scale"]
        ).astype(np.float32)

    transformed_protocol = (
        _encode_protocol_matrix(
            protocols,
            categories,
        )
    )

    transformed = np.hstack([
        transformed_numeric,
        transformed_protocol,
    ])

    reference_median = [
        float(value)
        for value in np.median(
            transformed,
            axis=0,
        )
    ]

    dictionary_digest = data_dictionary_sha256(
        feature_profile
    )

    core = {
        "artifact_version": ARTIFACT_VERSION,
        "feature_schema_version": SCHEMA_VERSION,
        "dictionary_sha256": dictionary_digest,
        "feature_order": feature_order,
        "numeric_feature_order": numeric_feature_order,
        "numeric_parameters": fitted_numeric,
        "categorical_parameters": categorical_parameters,
        "feature_groups": feature_groups,
        "reference_median": reference_median,
    }

    if numeric_transform != "identity":

        core["numeric_transform"] = (
            numeric_transform
        )

    if feature_profile != "baseline":

        core["feature_profile"] = (
            feature_profile
        )

    return {
        "preprocessing_id": _preprocessing_id(core),
        **core,
        "dropped_numeric_features": dropped_numeric,
    }


def fit_preprocessing_records(
    records: Sequence[TrafficRecord],
    *,
    numeric_transform: str = "identity",
    feature_profile: str = "baseline",
) -> tuple[dict[str, Any], Counter]:
    """Clean and fit preprocessing parameters from TrafficRecord instances."""

    if feature_profile not in SUPPORTED_FEATURE_PROFILES:

        raise ValueError(
            f"Unsupported feature profile: {feature_profile}"
        )

    numeric_names = tuple(
        NUMERIC_COLUMNS.values()
    )

    if feature_profile == "directional_v1":

        numeric_names = (
            *numeric_names,
            *DERIVED_FEATURE_NAMES,
        )

    elif feature_profile == "temporal_v1":

        numeric_names = (
            *numeric_names,
            *TEMPORAL_FEATURE_NAMES,
        )

    elif feature_profile == "extended_v1":

        numeric_names = (
            *numeric_names,
            *EXTENDED_NUMERIC_COLUMNS.values(),
        )

    elif feature_profile == "extended_window_v1":

        numeric_names = (
            *numeric_names,
            *EXTENDED_WINDOW_NUMERIC_COLUMNS.values(),
        )

    matrix = np.empty(
        (
            len(records),
            len(numeric_names),
        ),
        dtype=np.float64,
    )

    protocols: list[str] = []

    rejected: Counter = Counter()

    used = 0

    for record in records:

        try:

            cleaned = clean_features(
                record,
                feature_profile=feature_profile,
            )

            cleaned = apply_feature_profile(
                cleaned,
                feature_profile,
                temporal_values=record.raw_features,
            )

        except ValueError as error:

            rejected[
                str(error).removeprefix(
                    f"{record.record_id}: "
                )
            ] += 1

            continue

        matrix[used] = [
            cleaned[name]
            for name in numeric_names
        ]

        protocols.append(
            str(cleaned["protocol"])
        )

        used += 1

    if used == 0:

        raise ValueError(
            "No valid training records available after cleaning"
        )

    artifact = fit_preprocessing_from_cleaned(
        matrix[:used],
        protocols,
        numeric_names,
        numeric_transform=numeric_transform,
        feature_profile=feature_profile,
    )

    return artifact, rejected


class FeatureTransformer:
    """Apply frozen M02 preprocessing parameters to TrafficRecord objects."""

    def __init__(
        self,
        parameters: Mapping[str, Any],
    ) -> None:

        self._validate(parameters)

        self._parameters = json.loads(
            json.dumps(
                parameters,
                allow_nan=False,
            )
        )

        self.preprocessing_id: str = str(
            self._parameters["preprocessing_id"]
        )

        self.numeric_transform = self._parameters.get(
            "numeric_transform",
            "identity",
        )

        self.feature_profile = self._parameters.get(
            "feature_profile",
            "baseline",
        )

        self.schema_version: str = str(
            self._parameters["feature_schema_version"]
        )

        self.dictionary_sha256: str = str(
            self._parameters["dictionary_sha256"]
        )

        self._numeric_order: tuple[str, ...] = tuple(
            self._parameters["numeric_feature_order"]
        )

        self._numeric_params: dict[
            str, dict[str, Any]
        ] = self._parameters["numeric_parameters"]

        protocol_spec = self._parameters[
            "categorical_parameters"
        ]["protocol"]

        self._protocol_categories: tuple[str, ...] = tuple(
            protocol_spec["categories"]
        )

        self._protocol_index: dict[str, int] = {
            category: idx
            for idx, category in enumerate(
                self._protocol_categories
            )
        }

        self._unknown_protocol_index: int = (
            self._protocol_index[
                protocol_spec["unknown_category"]
            ]
        )

        self.feature_names: tuple[str, ...] = tuple(
            self._parameters["feature_order"]
        )

        self.feature_groups: dict[
            str, tuple[str, ...]
        ] = {
            group: tuple(cols)
            for group, cols in self._parameters[
                "feature_groups"
            ].items()
        }

        self._reference_vector: NDArray[np.float32] = (
            np.asarray(
                self._parameters["reference_median"],
                dtype=np.float32,
            )
        )

        self._reference_vector.setflags(
            write=False
        )

        self._medians = np.array(
            [
                self._numeric_params[name]["median"]
                for name in self._numeric_order
            ],
            dtype=np.float64,
        )

        self._means = np.array(
            [
                self._numeric_params[name]["mean"]
                for name in self._numeric_order
            ],
            dtype=np.float64,
        )

        self._scales = np.array(
            [
                self._numeric_params[name]["scale"]
                for name in self._numeric_order
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _validate(
        parameters: Mapping[str, Any],
    ) -> None:

        if (
            parameters.get(
                "feature_profile",
                "baseline",
            )
            not in SUPPORTED_FEATURE_PROFILES
        ):

            raise ValueError(
                "Unsupported feature profile"
            )

        if (
            parameters.get("artifact_version")
            != ARTIFACT_VERSION
        ):

            raise ValueError(
                "Unsupported preprocessing artifact version"
            )

        if (
            parameters.get("feature_schema_version")
            != SCHEMA_VERSION
        ):

            raise ValueError(
                f"Preprocessing schema mismatch: "
                f"expected {SCHEMA_VERSION!r}, "
                f"got {parameters.get('feature_schema_version')!r}"
            )

        if (
            parameters.get(
                "numeric_transform",
                "identity",
            )
            not in SUPPORTED_NUMERIC_TRANSFORMS
        ):

            raise ValueError(
                "Unsupported numeric transform"
            )

        expected_dict_hash = data_dictionary_sha256(
            parameters.get(
                "feature_profile",
                "baseline",
            )
        )

        if (
            parameters.get("dictionary_sha256")
            != expected_dict_hash
        ):

            raise ValueError(
                "Preprocessing data dictionary SHA-256 mismatch"
            )

        if not parameters.get("preprocessing_id"):

            raise ValueError(
                "Missing preprocessing_id"
            )

        numeric_order = parameters.get(
            "numeric_feature_order"
        )

        numeric_params = parameters.get(
            "numeric_parameters"
        )

        if (
            not numeric_order
            or not isinstance(
                numeric_params,
                Mapping,
            )
        ):

            raise ValueError(
                "Missing numeric preprocessing parameters"
            )

        for name in numeric_order:

            stats = numeric_params.get(name)

            if not isinstance(stats, Mapping):

                raise ValueError(
                    f"Missing numeric statistics for {name}"
                )

            for field in (
                "median",
                "mean",
                "scale",
            ):

                val = stats.get(field)

                if (
                    not isinstance(
                        val,
                        (int, float),
                    )
                    or isinstance(val, bool)
                    or not isfinite(val)
                ):

                    raise ValueError(
                        f"Invalid {field} for feature {name}"
                    )

            if stats["scale"] <= 0:

                raise ValueError(
                    f"Non-positive scale for feature {name}"
                )

        categorical = parameters.get(
            "categorical_parameters"
        )

        if (
            not isinstance(categorical, Mapping)
            or "protocol" not in categorical
        ):

            raise ValueError(
                "Missing protocol categorical encoding parameters"
            )

        protocol_spec = categorical["protocol"]

        categories = protocol_spec.get(
            "categories"
        )

        unknown_cat = protocol_spec.get(
            "unknown_category"
        )

        encoded_features = protocol_spec.get(
            "encoded_features"
        )

        if (
            not categories
            or unknown_cat not in categories
            or encoded_features != [
                f"protocol={c}"
                for c in categories
            ]
        ):

            raise ValueError(
                "Invalid protocol categorical specification"
            )

        expected_order = [
            *numeric_order,
            *encoded_features,
        ]

        if list(
            parameters.get(
                "feature_order",
                [],
            )
        ) != expected_order:

            raise ValueError(
                "feature_order does not match "
                "numeric and categorical specifications"
            )

        reference = parameters.get(
            "reference_median"
        )

        if (
            not isinstance(reference, Sequence)
            or len(reference) != len(expected_order)
        ):

            raise ValueError(
                "reference_median length does not match feature_order"
            )

        if not all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and isfinite(v)
            for v in reference
        ):

            raise ValueError(
                "reference_median contains non-finite values"
            )

    @classmethod
    def from_file(
        cls,
        path: Path,
    ) -> "FeatureTransformer":

        data = json.loads(
            Path(path).read_text(
                encoding="utf-8"
            )
        )

        return cls(data)

    @property
    def input_dim(self) -> int:

        return len(self.feature_names)

    @property
    def reference_vector(
        self,
    ) -> NDArray[np.float32]:

        return self._reference_vector

    def to_dict(self) -> dict[str, Any]:

        return json.loads(
            json.dumps(
                self._parameters,
                allow_nan=False,
            )
        )

    def transform_cleaned(
        self,
        cleaned: Mapping[
            str, float | str | None
        ],
        *,
        temporal_values=None,
    ) -> NDArray[np.float32]:

        cleaned = apply_feature_profile(
            cleaned,
            self.feature_profile,
            temporal_values=temporal_values,
        )

        raw_num = np.array(
            [
                np.nan
                if cleaned[name] is None
                else float(cleaned[name])
                for name in self._numeric_order
            ],
            dtype=np.float64,
        )

        # Apply numeric transformation exactly once.

        raw_num = apply_numeric_transform(
            raw_num,
            self.numeric_transform,
        )

        imputed = np.where(
            np.isnan(raw_num),
            self._medians,
            raw_num,
        )

        scaled = (
            (imputed - self._means)
            / self._scales
        ).astype(np.float32)

        protocol_vec = np.zeros(
            len(self._protocol_categories),
            dtype=np.float32,
        )

        protocol_value = str(
            cleaned.get(
                "protocol",
                UNKNOWN_CATEGORY,
            )
        )

        protocol_vec[
            self._protocol_index.get(
                protocol_value,
                self._unknown_protocol_index,
            )
        ] = 1.0

        values = np.concatenate([
            scaled,
            protocol_vec,
        ]).astype(
            np.float32,
            copy=False,
        )

        if not np.isfinite(values).all():

            raise ValueError(
                "Transformed feature vector contains non-finite values"
            )

        return values

    def transform_record(
        self,
        record: TrafficRecord,
    ) -> FeatureVector:

        cleaned = clean_features(
            record,
            feature_profile=self.feature_profile,
        )

        values = self.transform_cleaned(
            cleaned,
            temporal_values=record.raw_features,
        )

        return FeatureVector(
            record_id=record.record_id,
            preprocessing_id=self.preprocessing_id,
            feature_names=self.feature_names,
            feature_values=values,
        )

    def transform_records(
        self,
        records: Sequence[TrafficRecord],
    ) -> tuple[
        list[FeatureVector],
        list[dict[str, str]],
    ]:
        """Transform records while isolating validation errors."""

        vectors: list[FeatureVector] = []

        errors: list[dict[str, str]] = []

        for record in records:

            try:

                vectors.append(
                    self.transform_record(record)
                )

            except ValueError as error:

                errors.append({
                    "record_id": record.record_id,
                    "stage": "M02",
                    "error": str(error),
                })

        return vectors, errors

    def transform_batch_matrix(
        self,
        records: Sequence[TrafficRecord],
    ) -> tuple[
        NDArray[np.float32],
        list[TrafficRecord],
        list[dict[str, str]],
    ]:
        """Transform records into a contiguous float32 matrix."""

        if not records:

            return (
                np.empty(
                    (0, self.input_dim),
                    dtype=np.float32,
                ),
                [],
                [],
            )

        valid_records: list[TrafficRecord] = []

        errors: list[dict[str, str]] = []

        num_rows: list[list[float]] = []

        protocol_indices: list[int] = []

        for record in records:

            try:

                cleaned = clean_features(
                    record,
                    feature_profile=self.feature_profile,
                )

                cleaned = apply_feature_profile(
                    cleaned,
                    self.feature_profile,
                    temporal_values=record.raw_features,
                )

            except ValueError as error:

                errors.append({
                    "record_id": record.record_id,
                    "stage": "M02",
                    "error": str(error),
                })

                continue

            num_rows.append([
                np.nan
                if cleaned[name] is None
                else float(cleaned[name])
                for name in self._numeric_order
            ])

            protocol_value = str(
                cleaned.get(
                    "protocol",
                    UNKNOWN_CATEGORY,
                )
            )

            protocol_indices.append(
                self._protocol_index.get(
                    protocol_value,
                    self._unknown_protocol_index,
                )
            )

            valid_records.append(record)

        if not valid_records:

            return (
                np.empty(
                    (0, self.input_dim),
                    dtype=np.float32,
                ),
                [],
                errors,
            )

        raw_num = np.asarray(
            num_rows,
            dtype=np.float64,
        )

        # Apply numeric transformation exactly once.

        raw_num = apply_numeric_transform(
            raw_num,
            self.numeric_transform,
        )

        imputed = np.where(
            np.isnan(raw_num),
            self._medians,
            raw_num,
        )

        scaled = (
            (imputed - self._means)
            / self._scales
        ).astype(np.float32)

        proto_matrix = np.zeros(
            (
                len(valid_records),
                len(self._protocol_categories),
            ),
            dtype=np.float32,
        )

        proto_matrix[
            np.arange(len(valid_records)),
            protocol_indices,
        ] = 1.0

        matrix = np.hstack([
            scaled,
            proto_matrix,
        ]).astype(
            np.float32,
            copy=False,
        )

        if not np.isfinite(matrix).all():

            raise ValueError(
                "Transformed batch matrix contains non-finite values"
            )

        return matrix, valid_records, errors