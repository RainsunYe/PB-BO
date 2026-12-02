import csv
import tempfile
import unittest
from pathlib import Path

from pbbo.data import FeatureData
from pbbo.search import _parameters
from pbbo.schema import PARAM_ORDER, validate_value_tensors
from scripts.offline_data import (
    build_value_data,
    derive_value_vocab,
    verify_cached_parameter_values,
)


def design(config_id, value):
    return {"config_id": str(config_id), **dict.fromkeys(PARAM_ORDER, str(value))}


class FeaturePackTests(unittest.TestCase):
    def setUp(self):
        self.records = [design(20, 1), design(40, 4)]
        self.vocab = derive_value_vocab(self.records)
        self.values = build_value_data(self.records, self.vocab)

    def test_value_basis_checks_raw_and_normalized_columns(self):
        validate_value_tensors(self.values, self.vocab)
        self.values["norm_scalars"][1, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "fetchWidth"):
            validate_value_tensors(self.values, self.vocab)

    def test_value_basis_rejects_overlapping_discrete_ids(self):
        self.vocab["param_offsets"][PARAM_ORDER[1]] = 1
        with self.assertRaisesRegex(ValueError, "invalid IDs"):
            build_value_data(self.records, self.vocab)

    def test_bert_cache_verifies_values_after_reindexing(self):
        verify_cached_parameter_values(self.values, [1, 0], self.records[::-1], self.vocab)
        with self.assertRaisesRegex(ValueError, "config 40, fetchWidth"):
            verify_cached_parameter_values(self.values, [1], [design(40, 1)], self.vocab)

    def test_candidate_csv_checks_parameter_values_for_matching_id(self):
        data = FeatureData.__new__(FeatureData)
        data.ids = [20, 40]
        data.value_basis = self.vocab
        data.inputs = {"value_id": self.values["discrete_ids"]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidates.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["config_id", *PARAM_ORDER])
                writer.writeheader()
                writer.writerows([self.records[0], dict(self.records[1], fetchWidth="1")])
            candidates = _parameters(path)
        data.validate_parameters(0, candidates["20"])
        with self.assertRaisesRegex(ValueError, "Candidate 40: CSV fetchWidth=1, feature pack expects 4"):
            data.validate_parameters(1, candidates["40"])
        data.value_basis = None
        data.validate_parameters(1, candidates["40"])


if __name__ == "__main__":
    unittest.main()
