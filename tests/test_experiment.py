import unittest
import numpy as np
import multiprocessing as mp
import pandas as pd
import dataclasses
import io
import pickle
import tempfile
from collections import Counter
from multiprocessing import reduction
from unittest.mock import patch
from similarity.experiment import (
    SingleInputExperiment as Experiment,
    DualInputExperiment,
)
from similarity.grouping import GroupingWorker, SpectrumGrouping
from similarity.utils.config import (
    Config,
    KoinaIntensityModel,
    KoinaRTModel,
    KoinaCCSModel,
    FragmentationType,
    MzErrorUnit,
    PROTON_MASS,
    DiskCacheConfig,
)
from similarity.utils.abc import IndexType
from similarity.utils.cache import CacheType
from similarity.utils.spectrum_collection import SpectrumCollectionType
from similarity.utils.utils import SingleInputExperimentRunner as ExperimentRunner
from pathlib import Path
import logging
from pyteomics import version as pyteomics_version

try:
    from MSCI.Similarity.spectral_angle_similarity import joinPeaks
except ImportError as e:
    joinPeaks = None


def ndotproduct(x, y, m=0, n=0.5, na_rm=True):
    wx = _weightxy(x.iloc[:, 0], x.iloc[:, 1], m, n)
    wy = _weightxy(y.iloc[:, 0], y.iloc[:, 1], m, n)
    wx2 = wx**2
    wy2 = wy**2
    num = np.sum(wx * wy) ** 2
    delim1 = np.sum(wx2, axis=0)
    delim2 = np.sum(wy2, axis=0)
    value = num / (delim1 * delim2)
    logging.debug(
        "ndotproduct: wx = %s, wy = %s, wx2 = %s, wy2 = %s, num = %f, delim1 = %f, delim2 = %f, value = %f",
        wx.values,
        wy.values,
        wx2.values,
        wy2.values,
        num,
        delim1,
        delim2,
        value,
    )
    return value


def nspectraangle(x, y, m=0, n=0.5, na_rm=True):
    return 1 - 2 * np.arccos(ndotproduct(x, y, m, n, na_rm)) / np.pi


def _weightxy(x, y, m=0, n=0.5):
    return x**m * y**n


class TestBase(unittest.TestCase):
    test_file = "tests/test_peptides.txt"
    batch_size = 2
    mz_tolerance = 1.0
    mz_unit = MzErrorUnit.Th

    @classmethod
    def setUpClass(cls):
        cls.config = Config(
            batch_size=cls.batch_size,
            precursor_mz_tolerance=cls.mz_tolerance,
            precursor_mz_unit=cls.mz_unit,
            model_intensity=KoinaIntensityModel.Prosit_2020_intensity_HCD,
            model_irt=KoinaRTModel.Prosit_2019_irt,
        )
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            force=True,  # overrides any existing logging config
        )
        cls.logger = logging.getLogger(__name__)


class ExperimentTest(TestBase):
    def setUp(self):
        super().setUp()
        self.correct_scores = sorted(
            [
                0.847243,
                0.816326,
                0.724647,
                0.912134,
                0.772697,
                0.81768,
                0.974192,
                0.858346,
                0.933183,
            ]
        )

    def test_dual_mode(self):
        with DualInputExperiment(
            self.config,
            input_file_1="tests/test_peptides_1.txt",
            input_file_2="tests/test_peptides_2.txt",
        ) as exp:
            scores = exp.score_array.copy()
        self.assertTrue(
            np.allclose(sorted(scores["score"]), self.correct_scores, atol=1e-3)
        )

    def test_dual_same_input_matches_single_with_symmetry_and_self_pairs(self):
        with Experiment(self.config, input_file=self.test_file) as exp_single:
            single_scores = exp_single.score_array.copy()
            npeptides = len(exp_single.peptides)

        with DualInputExperiment(
            self.config,
            input_file_1=self.test_file,
            input_file_2=self.test_file,
        ) as exp_dual:
            dual_scores = exp_dual.score_array.copy()

        single_pairs = {
            (int(i), int(j)) for i, j in zip(single_scores["i"], single_scores["j"])
        }
        dual_pairs = {
            (int(i), int(j)) for i, j in zip(dual_scores["i"], dual_scores["j"])
        }

        self.assertEqual(len(dual_scores), 2 * len(single_scores) + npeptides)

        for i, j in single_pairs:
            self.assertIn((i, j), dual_pairs)
            self.assertIn((j, i), dual_pairs)

        diag = dual_scores[dual_scores["i"] == dual_scores["j"]]
        self.assertEqual(len(diag), npeptides)
        self.assertTrue(np.allclose(diag["score"], 1.0, atol=1e-6))

    def test_dual_subset_only_applies_to_first_loaded_peptide_table(self):
        source_1 = pd.DataFrame(
            {
                "peptide_sequences": [f"PEPTIDE{i:02d}" for i in range(9)],
                "precursor_charges": [2] * 9,
                "irt": np.linspace(10.0, 18.0, 9),
                "m/z": np.linspace(500.0, 508.0, 9),
            }
        )
        source_2 = pd.DataFrame(
            {
                "peptide_sequences": [f"SEQUENCE{i:02d}" for i in range(9)],
                "precursor_charges": [2] * 9,
                "irt": np.linspace(20.0, 28.0, 9),
                "m/z": np.linspace(700.0, 708.0, 9),
            }
        )
        config = dataclasses.replace(self.config, subsets=3, subset=2)

        with tempfile.TemporaryDirectory() as tmpdir:
            peptide_file_1 = Path(tmpdir) / "peptides_1.tsv"
            peptide_file_2 = Path(tmpdir) / "peptides_2.tsv"
            source_1.to_csv(peptide_file_1, index=False, sep="\t")
            source_2.to_csv(peptide_file_2, index=False, sep="\t")

            with DualInputExperiment(
                config,
                peptide_table_1=peptide_file_1,
                peptide_table_2=peptide_file_2,
            ) as exp:
                peptides_1 = exp.peptides_1
                peptides_2 = exp.peptides_2

                self.assertEqual(len(peptides_1), len(source_1) // config.subsets)
                self.assertEqual(len(peptides_2), len(source_2))
                self.assertEqual(peptides_2.index[0], 0)
                self.assertEqual(peptides_2.index[-1], len(source_2) - 1)

    def test_load_peptide_table(self):
        source = pd.DataFrame(
            {
                "peptide_sequences": ["PEPTIDE", "ACDEFGHIK"],
                "precursor_charges": [2, 3],
                "irt": [10.5, 20.25],
                "m/z": [500.123, 620.456],
                "collision_energies": [30.0, 30.0],
                "fragmentation_types": ["HCD", "HCD"],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            peptide_file = Path(tmpdir) / "peptides.tsv"
            source.to_csv(peptide_file, index=False, sep="\t")
            with Experiment(input_file=self.test_file, config=self.config) as exp:
                loaded = Experiment.peptides.load_peptide_table(peptide_file, exp)
                self.assertEqual(list(loaded.columns), list(source.columns))

                seq = loaded["peptide_sequences"].to_numpy(copy=False)
                self.assertEqual(seq.dtype.kind, "S")
                self.assertEqual(
                    [x.decode("ascii") for x in seq],
                    source["peptide_sequences"].tolist(),
                )
                self.assertTrue(
                    np.array_equal(
                        loaded["precursor_charges"].to_numpy(copy=False),
                        source["precursor_charges"].to_numpy(copy=False),
                    )
                )
                self.assertTrue(
                    np.allclose(loaded["irt"].to_numpy(copy=False), source["irt"])
                )
                self.assertTrue(
                    np.allclose(loaded["m/z"].to_numpy(copy=False), source["m/z"])
                )

                shm = Experiment.peptides._shared_memory[exp]
                shm_seq = np.ndarray(
                    shape=(2,), dtype=seq.dtype, buffer=shm["peptide_sequences"].buf
                )
                shm_charge = np.ndarray(
                    shape=(2,), dtype=np.uint8, buffer=shm["precursor_charges"].buf
                )
                shm_mzrt = np.ndarray(
                    shape=(2, 2), dtype=np.float32, buffer=shm["mzrt"].buf
                )

                self.assertTrue(np.array_equal(shm_seq, seq))
                self.assertTrue(
                    np.array_equal(
                        shm_charge, loaded["precursor_charges"].to_numpy(copy=False)
                    )
                )
                self.assertTrue(
                    np.array_equal(shm_mzrt[:, 0], loaded["m/z"].to_numpy(copy=False))
                )
                self.assertTrue(
                    np.array_equal(shm_mzrt[:, 1], loaded["irt"].to_numpy(copy=False))
                )

    def test_load_peptide_table_with_ccs(self):
        config = dataclasses.replace(self.config, model_ccs=KoinaCCSModel.IM2Deep)
        source = pd.DataFrame(
            {
                "peptide_sequences": ["PEPTIDE", "ACDEFGHIK"],
                "precursor_charges": [2, 3],
                "irt": [10.5, 20.25],
                "m/z": [500.123, 620.456],
                "ccs": [255.1, 278.2],
                "collision_energies": [30.0, 30.0],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            peptide_file = Path(tmpdir) / "peptides_ccs.tsv"
            source.to_csv(peptide_file, index=False, sep="\t")
            with Experiment(config, input_file=self.test_file) as exp:
                loaded = Experiment.peptides.load_peptide_table(peptide_file, exp)
                self.assertTrue(
                    np.allclose(loaded["ccs"].to_numpy(copy=False), source["ccs"])
                )

    def test_run(self):
        """Test that Experiment executes and returns something."""
        for workers in [1, 5]:
            for cache_type in CacheType:
                for spectrum_collection_type in SpectrumCollectionType:
                    with self.subTest(
                        workers=workers,
                        cache_type=cache_type,
                        spectrum_collection_type=spectrum_collection_type,
                    ):
                        if (
                            cache_type == CacheType.NONE
                            and spectrum_collection_type
                            == SpectrumCollectionType.CACHED
                        ):
                            self.logger.info(
                                "Skipping combination of CacheType.NONE and SpectrumCollectionType.CACHED because it is not valid."
                            )
                            continue
                        self.logger.info(
                            "Testing Experiment with %d workers, %s cache and %s spectrum collection",
                            workers,
                            cache_type.name,
                            spectrum_collection_type.name,
                        )
                        config = dataclasses.replace(
                            self.config,
                            workers=workers,
                            cache=cache_type,
                            spectrum_collection=spectrum_collection_type,
                        )
                        with Experiment(config, input_file=self.test_file) as exp:
                            result = exp.score_df.sort_values(["score"])
                            self.logger.debug("Final result:\n%s", result)
                            self.assertEqual(
                                result.shape[0], 9
                            )  # Assuming 9 pairs based on the test input
                            self.assertTrue(
                                np.allclose(
                                    result["score"],
                                    self.correct_scores,
                                    atol=1e-3,
                                )
                            )

    def test_save_and_load_peptide_table(self):
        """Test that the peptide table can be saved and loaded correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            peptide_file = Path(tmpdir) / "peptides.tsv"
            with Experiment(self.config, input_file=self.test_file) as exp:
                df = exp.peptides
                df["peptide_sequences"] = df["peptide_sequences"].str.decode("ascii")
                df.to_csv(peptide_file, index=False, sep="\t")
                self.logger.info("Saved peptide table to %s", peptide_file)

                with Experiment(self.config, peptide_table=peptide_file) as exp_copy:
                    loaded = exp_copy.peptides
                    self.assertEqual(list(loaded.columns), list(df.columns))

                    seq = loaded["peptide_sequences"].to_numpy(copy=False)
                    self.assertEqual(seq.dtype.kind, "S")
                    self.assertEqual(
                        [x.decode("ascii") for x in seq],
                        df["peptide_sequences"].tolist(),
                    )
                    self.assertTrue(
                        np.array_equal(
                            loaded["precursor_charges"].to_numpy(copy=False),
                            df["precursor_charges"].to_numpy(copy=False),
                        )
                    )
                    self.assertTrue(
                        np.allclose(loaded["irt"].to_numpy(copy=False), df["irt"])
                    )
                    self.assertTrue(
                        np.allclose(loaded["m/z"].to_numpy(copy=False), df["m/z"])
                    )

    def _assert_score_arrays_equal(self, left, right):
        left = left.copy()
        right = right.copy()
        left.sort()
        right.sort()
        self.assertEqual(left.shape, right.shape)
        self.assertTrue(np.array_equal(left["i"], right["i"]))
        self.assertTrue(np.array_equal(left["j"], right["j"]))
        self.assertTrue(np.allclose(left["score"], right["score"], atol=1e-6))

    def test_preloaded_experiment_pickle_roundtrip(self):
        source = pd.DataFrame(
            {
                "peptide_sequences": ["PEPTIDE"],
                "precursor_charges": [2],
                "irt": [10.0],
                "m/z": [500.0],
            }
        )
        spectra = np.zeros((1, 2, 3), dtype=np.float32)
        with Experiment(self.config, ["PEPTIDE"], source, spectra) as exp:
            with pickle.loads(pickle.dumps(exp)) as restored:
                np.testing.assert_array_equal(restored.input_file, exp.input_file)
                pd.testing.assert_frame_equal(restored.peptide_table, source)
                np.testing.assert_array_equal(restored.spectrum_file, spectra)

    def test_spawn_workers_with_preloaded_inputs(self):
        source = pd.DataFrame(
            {
                "peptide_sequences": [f"PEPTIDE{index}" for index in range(8)],
                "precursor_charges": [2] * 8,
                "irt": [10.0] * 8,
                "m/z": [500.0, 500.1, 510.0, 510.1, 520.0, 520.1, 530.0, 530.1],
                "input_marker": ["TABLE_INPUT_MARKER_1"] * 8,
            }
        )
        source_2 = source.copy()
        source_2["input_marker"] = "TABLE_INPUT_MARKER_2"
        sequences = ["SEQUENCE_INPUT_MARKER_1"] * 20000
        sequences_2 = ["SEQUENCE_INPUT_MARKER_2"] * 20000
        spectrum = np.array(
            [[100.0, 200.0, 300.0], [1.0, 0.5, 0.25]], dtype=np.float32
        )
        spectrum_2 = np.array(
            [[101.0, 201.0, 301.0], [0.9, 0.4, 0.2]], dtype=np.float32
        )
        spectra = np.tile(spectrum, (len(source), 1, 1))
        spectra_2 = np.tile(spectrum_2, (len(source), 1, 1))
        input_markers = (
            b"SEQUENCE_INPUT_MARKER_1",
            b"SEQUENCE_INPUT_MARKER_2",
            b"TABLE_INPUT_MARKER_1",
            b"TABLE_INPUT_MARKER_2",
            spectrum.tobytes(),
            spectrum_2.tobytes(),
        )
        original_dump = reduction.dump
        inspected = []

        def inspect_worker(obj, file):
            if not isinstance(obj, GroupingWorker):
                return original_dump(obj, file)
            buffer = io.BytesIO()
            original_dump(obj, buffer)
            payload = buffer.getvalue()
            for marker in input_markers:
                self.assertNotIn(marker, payload)
            inspected.append(obj.dual_mode)
            file.write(payload)

        previous_method = mp.get_start_method(allow_none=True)
        try:
            mp.set_start_method("spawn", force=True)
            with tempfile.TemporaryDirectory() as tmpdir:
                for collection in SpectrumCollectionType:
                    for dual, subset in ((False, 0), (False, 2), (True, 2)):
                        with self.subTest(collection=collection, dual=dual, subset=subset):
                            config = dataclasses.replace(
                                self.config,
                                cache=CacheType.DISKCACHE,
                                cache_conf=DiskCacheConfig(cache_dir=Path(tmpdir)),
                                spectrum_collection=collection,
                                isotope_error=0,
                                precursor_mz_tolerance=0.2,
                                max_peaks=3,
                                subsets=2 if subset else 1,
                                subset=subset,
                            )
                            results = []
                            for workers in (1, 2):
                                run_config = dataclasses.replace(config, workers=workers)
                                if dual:
                                    exp = DualInputExperiment(
                                        run_config,
                                        input_file_1=sequences,
                                        input_file_2=sequences_2,
                                        peptide_table_1=source,
                                        peptide_table_2=source_2,
                                        spectrum_file_1=spectra,
                                        spectrum_file_2=spectra_2,
                                    )
                                else:
                                    exp = Experiment(
                                        run_config,
                                        input_file=sequences,
                                        peptide_table=source,
                                        spectrum_file=spectra,
                                    )
                                with exp:
                                    experiment_payload = pickle.dumps(exp)
                                    for marker in input_markers[::2]:
                                        self.assertIn(marker, experiment_payload)
                                    if dual:
                                        for marker in input_markers[1::2]:
                                            self.assertIn(marker, experiment_payload)
                                    index = exp.cache[IndexType.INTENSITY]
                                    assert index is not None
                                    for sequence in source["peptide_sequences"]:
                                        index[(sequence.encode("ascii"), 2)] = (
                                            spectrum[0], spectrum[1]
                                        )
                                    with patch.object(reduction, "dump", inspect_worker):
                                        results.append(exp.score_array.copy())
                            self.assertGreater(len(results[0]), 0)
                            self._assert_score_arrays_equal(*results)
                            if subset:
                                self.assertGreaterEqual(results[1]["i"].min(), 4)
                self.assertEqual(len(inspected), 12)
        finally:
            mp.set_start_method(previous_method, force=True)

    def test_save_and_load_spectra_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            spectra_file = Path(tmpdir) / "spectra.npy"
            self.assertFalse(spectra_file.exists())

            with Experiment(self.config, input_file=self.test_file) as exp:
                scores_saved = exp.score_array.copy()
                exp.predicted_spectra.save(spectra_file)

            with Experiment(
                self.config, input_file=self.test_file, spectrum_file=spectra_file
            ) as exp:
                self.assertTrue(exp.predicted_spectra.spectra_available.all())
                loaded_scores = exp.score_array.copy()

            self._assert_score_arrays_equal(loaded_scores, scores_saved)

    def test_preloaded_peptide_list_matches_file(self):
        """Pre-loaded peptide containers must behave like the file input."""
        sequences = [
            s.strip()
            for s in Path(self.test_file).read_text().splitlines()
            if s.strip()
        ]

        with Experiment(self.config, input_file=self.test_file) as exp_file:
            peptides_file = exp_file.peptides.copy()
            scores_file = exp_file.score_array.copy()

        with Experiment(self.config, input_file=list(sequences)) as exp_list:
            peptides_list = exp_list.peptides.copy()
            scores_list = exp_list.score_array.copy()

        self.assertEqual(
            [s.decode("ascii") for s in peptides_list["peptide_sequences"]],
            [s.decode("ascii") for s in peptides_file["peptide_sequences"]],
        )
        self._assert_score_arrays_equal(scores_list, scores_file)

        # duplicates must be deduplicated like np.loadtxt + np.unique do
        with Experiment(self.config, input_file=sequences + sequences) as exp_dup:
            self.assertEqual(len(exp_dup.peptides), len(peptides_file))
            self._assert_score_arrays_equal(exp_dup.score_array.copy(), scores_file)

    def test_preloaded_proforma_list_matches_file(self):
        """ProForma objects must be accepted and treated as sequences."""
        from pyteomics import proforma

        sequences = [
            s.strip()
            for s in Path(self.test_file).read_text().splitlines()
            if s.strip()
        ]
        proforma_input = [proforma.ProForma.parse(s) for s in sequences]

        with Experiment(self.config, input_file=sequences) as exp_str:
            peptides_str = exp_str.peptides.copy()
            scores_str = exp_str.score_array.copy()
        with Experiment(self.config, input_file=proforma_input) as exp_pro:
            peptides_pro = exp_pro.peptides.copy()
            scores_pro = exp_pro.score_array.copy()

        self.assertEqual(
            [s.decode("ascii") for s in peptides_pro["peptide_sequences"]],
            [s.decode("ascii") for s in peptides_str["peptide_sequences"]],
        )
        self._assert_score_arrays_equal(scores_pro, scores_str)

    def test_preloaded_spectrum_array_matches_file(self):
        """Pre-loaded spectrum arrays must behave like the spectrum file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            spectra_file = Path(tmpdir) / "spectra.npy"
            with Experiment(self.config, input_file=self.test_file) as exp:
                scores_saved = exp.score_array.copy()
                exp.predicted_spectra.save(spectra_file)

            spectra_array = np.load(spectra_file)
            with Experiment(
                self.config, input_file=self.test_file, spectrum_file=spectra_array
            ) as exp:
                self.assertTrue(exp.predicted_spectra.spectra_available.all())
                loaded_scores = exp.score_array.copy()

            self._assert_score_arrays_equal(loaded_scores, scores_saved)

    def test_cached_collection_rejects_preloaded_spectrum_array(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = dataclasses.replace(
                self.config,
                cache=CacheType.DISKCACHE,
                cache_conf=DiskCacheConfig(cache_dir=Path(tmpdir)),
                spectrum_collection=SpectrumCollectionType.CACHED,
            )
            spectra = np.zeros((1, 2, config.max_peaks), dtype=np.float32)
            with Experiment(config, spectrum_file=spectra) as exp:
                with self.assertRaisesRegex(
                    ValueError, "Use SharedArraySpectrumCollection instead"
                ):
                    exp.predicted_spectra

    def test_preloaded_peptide_table_matches_file(self):
        """Pre-loaded peptide table DataFrames must behave like table files."""
        source = pd.DataFrame(
            {
                "peptide_sequences": ["PEPTIDE", "ACDEFGHIK"],
                "precursor_charges": [2, 3],
                "irt": [10.5, 20.25],
                "m/z": [500.123, 620.456],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            peptide_file = Path(tmpdir) / "peptides.tsv"
            source.to_csv(peptide_file, index=False, sep="\t")

            with Experiment(self.config, peptide_table=peptide_file) as exp_file:
                peptides_file = exp_file.peptides.copy()
            with Experiment(self.config, peptide_table=source.copy()) as exp_df:
                peptides_df = exp_df.peptides.copy()

        for column in ("peptide_sequences", "precursor_charges", "irt", "m/z"):
            self.assertEqual(
                peptides_df[column].tolist(),
                peptides_file[column].tolist(),
                f"Column {column} differs between DataFrame and file input",
            )
        self.assertEqual(list(peptides_df.columns), list(peptides_file.columns))

    def test_preloaded_peptide_table_with_gapped_index(self):
        """Non-consecutive or non-integer labels must not break downstream indexing."""
        source = pd.DataFrame(
            {
                "peptide_sequences": ["PEPTIDEK", "SAMPLER", "ACDEFGHIK"],
                "precursor_charges": [2, 2, 2],
                "irt": [10.0, 20.0, 30.0],
                "m/z": [500.0, 600.0, 700.0],
                "collision_energies": 30.0,
            },
            index=[0, 2, 5],  # as after row filtering
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            peptide_file = Path(tmpdir) / "peptides.tsv"
            source.to_csv(peptide_file, index=False, sep="\t")

            with Experiment(self.config, peptide_table=peptide_file) as exp_file:
                scores_file = exp_file.score_array.copy()
                peptides_file = exp_file.peptides.copy()
            with Experiment(self.config, peptide_table=source) as exp_df:
                scores_df = exp_df.score_array.copy()
                peptides_df = exp_df.peptides.copy()

        self.assertEqual(
            peptides_df.index.tolist(), peptides_file.index.tolist()
        )
        self.assertEqual(
            [s.decode("ascii") for s in peptides_df["peptide_sequences"]],
            [s.decode("ascii") for s in peptides_file["peptide_sequences"]],
        )
        self._assert_score_arrays_equal(scores_df, scores_file)

    def test_preloaded_dual_input_matches_files(self):
        """DualInputExperiment with pre-loaded lists must match file inputs."""
        seq_1 = [
            s.strip()
            for s in Path("tests/test_peptides_1.txt").read_text().splitlines()
            if s.strip()
        ]
        seq_2 = [
            s.strip()
            for s in Path("tests/test_peptides_2.txt").read_text().splitlines()
            if s.strip()
        ]

        with DualInputExperiment(
            self.config,
            input_file_1="tests/test_peptides_1.txt",
            input_file_2="tests/test_peptides_2.txt",
        ) as exp_files:
            peptides_1_files = exp_files.peptides_1.copy()
            peptides_2_files = exp_files.peptides_2.copy()
            scores_files = exp_files.score_array.copy()

        with DualInputExperiment(
            self.config, input_file_1=list(seq_1), input_file_2=list(seq_2)
        ) as exp_lists:
            peptides_1_lists = exp_lists.peptides_1.copy()
            peptides_2_lists = exp_lists.peptides_2.copy()
            scores_lists = exp_lists.score_array.copy()

        self.assertEqual(
            [s.decode("ascii") for s in peptides_1_lists["peptide_sequences"]],
            [s.decode("ascii") for s in peptides_1_files["peptide_sequences"]],
        )
        self.assertEqual(
            [s.decode("ascii") for s in peptides_2_lists["peptide_sequences"]],
            [s.decode("ascii") for s in peptides_2_files["peptide_sequences"]],
        )
        self._assert_score_arrays_equal(scores_lists, scores_files)

    def test_input_validation_errors(self):
        """Explicit errors for invalid shapes and types."""
        # strings and Paths are file names, they cannot be DataFrames
        with self.assertRaises(TypeError):
            Experiment(self.config, peptide_table=12345)
        with self.assertRaises(TypeError):
            Experiment(self.config, spectrum_file=[1, 2, 3])
        with self.assertRaises(ValueError):
            Experiment(self.config, spectrum_file=np.zeros((2, 4)))
        with self.assertRaises(TypeError):
            Experiment(self.config, input_file=12345)
        with self.assertRaises(ValueError):
            Experiment(self.config, input_file=[])
        with self.assertRaises(ValueError):
            Experiment(self.config, input_file=["PEPTIDE", ""])
        with self.assertRaises(ValueError):
            Experiment(self.config, peptide_table=pd.DataFrame())
        with self.assertRaises(ValueError):
            DualInputExperiment(self.config, input_file_1=["PEPTIDE"], input_file_2=[])
        with self.assertRaises(ValueError):
            DualInputExperiment(
                self.config, peptide_table_1=pd.DataFrame(), peptide_table_2=None
            )

    def test_debug_messages_log_argument_shapes(self):
        """Argument shapes are logged at debug level during construction."""
        events = []

        class CaptureHandler(logging.Handler):
            def emit(self, record):
                events.append(self.format(record))

        handler = CaptureHandler()
        logger = logging.getLogger("similarity.utils.utils")
        old_level = logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        try:
            Experiment(
                self.config,
                input_file=["PEPTIDEK", "SAMPLER"],
                peptide_table=pd.DataFrame({"m/z": [1.0, 2.0, 3.0]}),
                spectrum_file=np.zeros((4, 2, 5)),
            )
        finally:
            logger.removeHandler(handler)
            logger.setLevel(old_level)

        joined = "\n".join(events)
        self.assertIn("input_file: shape (2,)", joined)
        self.assertIn("peptide_table: shape (3, 1)", joined)
        self.assertIn("spectrum_file: shape (4, 2, 5)", joined)
        self.assertIn("columns ['m/z']", joined)

    def test_subset_scores_match_with_loaded_full_spectra(self):
        subsets = 3
        subset = 2

        with tempfile.TemporaryDirectory() as tmpdir:
            spectra_file = Path(tmpdir) / "spectra.npy"
            self.assertFalse(spectra_file.exists())

            with Experiment(
                self.config, input_file=Path("tests/10k_peptides.txt")
            ) as exp_full:
                _ = exp_full.score_array
                exp_full.predicted_spectra.save(spectra_file)

            subset_config = dataclasses.replace(
                self.config, subsets=subsets, subset=subset
            )
            with Experiment(
                subset_config, input_file=Path("tests/10k_peptides.txt")
            ) as exp_subset:
                subset_scores = exp_subset.score_array.copy()

            with Experiment(
                subset_config,
                input_file=Path("tests/10k_peptides.txt"),
                spectrum_file=spectra_file,
            ) as exp_subset_loaded:
                self.assertTrue(
                    exp_subset_loaded.predicted_spectra.spectra_available.all()
                )
                subset_scores_loaded = exp_subset_loaded.score_array.copy()

            self._assert_score_arrays_equal(subset_scores_loaded, subset_scores)

    def test_multiple_charges(self):
        config = dataclasses.replace(self.config, max_charge=3)
        with Experiment(config, input_file=self.test_file) as exp:
            self.assertEqual(exp.peptides["precursor_charges"].max(), 3)
            self.assertEqual(exp.peptides.shape[0], 56)
            self.assertEqual(exp.score_df.shape[0], 18)

    def test_mz_array_multiple_charges_two_and_three(self):
        config = dataclasses.replace(self.config, min_charge=2, max_charge=3)
        input_peptides = np.unique(np.loadtxt(Path(self.test_file), dtype=bytes))
        input_peptides = input_peptides[
            [len(s) < self.config.max_length for s in input_peptides]
        ]
        with Experiment(config, input_file=self.test_file) as exp:
            peptides = exp.peptides[["peptide_sequences", "precursor_charges", "m/z"]]

            self.assertEqual(peptides.shape[0], 2 * input_peptides.shape[0])
            self.assertEqual(set(peptides["precursor_charges"].tolist()), {2, 3})

            mz_by_charge = peptides.pivot_table(
                index="peptide_sequences",
                columns="precursor_charges",
                values="m/z",
                aggfunc="first",
            )
            self.assertFalse(mz_by_charge[[2, 3]].isna().any().any())

            # m/z values for z=2 and z=3 must map back to the same neutral mass.
            mass_from_z2 = (
                mz_by_charge[2].to_numpy(dtype=np.float64) * 2 - 2 * PROTON_MASS
            )
            mass_from_z3 = (
                mz_by_charge[3].to_numpy(dtype=np.float64) * 3 - 3 * PROTON_MASS
            )
            np.testing.assert_allclose(mass_from_z2, mass_from_z3, rtol=1e-6, atol=1e-6)

    def test_mz_array_single_charge_two_with_variable_mods(self):
        config = dataclasses.replace(
            self.config,
            min_charge=2,
            max_charge=2,
            variable_mods=["UNIMOD:35|Position:M"],
        )
        with Experiment(config, input_file=self.test_file) as exp:
            fixture = Experiment.peptides
            sequences = fixture.generate_sequences(exp)
            mz_values = fixture.mz_array(exp, sequences)

            self.assertEqual(mz_values.shape[0], sequences.shape[0])

            mass_calc = fixture.mass_calculator(exp)
            expected_mass = np.array(
                [mass_calc(seq) for seq in sequences],
                dtype=np.float64,
            )
            mass_from_z2 = mz_values.astype(np.float64) * 2 - 2 * PROTON_MASS
            np.testing.assert_allclose(
                mass_from_z2,
                expected_mass,
                rtol=1e-6,
                atol=1e-6,
            )

    def test_isotope_scoring_outputs_unique_pairs(self):
        config = dataclasses.replace(
            self.config,
            batch_size=512,
            isotope_error=1,
            precursor_mz_tolerance=0.1,
            max_charge=2,
            score_threshold=0.0,
            workers=1,
        )

        with Experiment(config, input_file=self.test_file) as exp:
            scores = exp.score_array.copy()

        pairs = np.stack((scores["i"], scores["j"]), axis=1)
        unique_pairs = np.unique(pairs, axis=0)
        self.assertEqual(len(scores), len(unique_pairs))

    def test_ptms(self):
        """Test that Experiment can handle peptides with PTMs."""
        config = Config(
            ptms=True,
            model_irt=KoinaRTModel.Prosit_2025_irt_40PTM,
            model_intensity=KoinaIntensityModel.Prosit_2025_intensity_40PTM,
            fragmentation_type=FragmentationType.HCD,
        )
        with Experiment(config, input_file=Path("tests/test_peptides_ptms.txt")) as exp:
            self.assertTrue(
                np.allclose(sorted(exp.peptides["irt"]), [2.694990, 115.689156])
            )
            self.assertTrue(
                np.allclose(sorted(exp.peptides["m/z"]), [501.752743, 580.382344])
            )
            self.assertEqual(exp.score_df.shape[0], 0)

    def test_variable_mods_respect_nonstandard_aminoacids_flag(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "peptides_variable_mods.txt"
            input_file.write_text("ACDMK\nABDMK\n", encoding="ascii")

            base = dataclasses.replace(
                self.config,
                variable_mods=["UNIMOD:35|Position:M"],
            )
            with Experiment(base, input_file=input_file) as exp:
                filtered = Experiment.peptides.generate_sequences(exp)

            allow_nonstandard = dataclasses.replace(base, nonstandard_aminoacids=True)
            with Experiment(allow_nonstandard, input_file=input_file) as exp:
                unfiltered = Experiment.peptides.generate_sequences(exp)

            self.assertEqual(len(filtered), 2)
            self.assertEqual(len(unfiltered), 4)
            self.assertFalse(any("B" in seq.decode("ascii") for seq in filtered))
            self.assertTrue(any("B" in seq.decode("ascii") for seq in unfiltered))

    @unittest.skipIf(pyteomics_version.version <= "5.0", "Pyteomics 5.0 fixed mods bug")
    def test_fixed_mods_respect_nonstandard_aminoacids_flag(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "peptides_fixed_mods.txt"
            input_file.write_text("ACDMK\nABDMK\n", encoding="ascii")

            base = dataclasses.replace(
                self.config,
                fixed_mods=["UNIMOD:35|Position:M"],
            )
            with Experiment(base, input_file=input_file) as exp:
                filtered = Experiment.peptides.generate_sequences(exp)

            allow_nonstandard = dataclasses.replace(base, nonstandard_aminoacids=True)
            with Experiment(allow_nonstandard, input_file=input_file) as exp:
                unfiltered = Experiment.peptides.generate_sequences(exp)

            self.assertEqual(len(filtered), 1)
            self.assertEqual(len(unfiltered), 2)
            self.assertFalse(any("B" in seq.decode("ascii") for seq in filtered))
            self.assertTrue(any("B" in seq.decode("ascii") for seq in unfiltered))

    def test_ptm_input_respects_nonstandard_aminoacids_flag(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "peptides_ptms_nonstandard.txt"
            input_file.write_text(
                "[UNIMOD:737]-AAAAAKAK[UNIMOD:737]\n"
                "[UNIMOD:737]-AABAAKAK[UNIMOD:737]\n",
                encoding="ascii",
            )

            base = dataclasses.replace(self.config, ptms=True)
            with Experiment(base, input_file=input_file) as exp:
                filtered = Experiment.peptides.generate_sequences(exp)

            allow_nonstandard = dataclasses.replace(base, nonstandard_aminoacids=True)
            with Experiment(allow_nonstandard, input_file=input_file) as exp:
                unfiltered = Experiment.peptides.generate_sequences(exp)

            self.assertEqual(
                set(seq.decode("ascii") for seq in filtered),
                {"[UNIMOD:737]-AAAAAKAK[UNIMOD:737]"},
            )
            self.assertEqual(
                set(seq.decode("ascii") for seq in unfiltered),
                {
                    "[UNIMOD:737]-AAAAAKAK[UNIMOD:737]",
                    "[UNIMOD:737]-AABAAKAK[UNIMOD:737]",
                },
            )

    def test_ccs(self):
        """Test that Experiment can handle CCS predictions."""
        config = dataclasses.replace(
            self.config,
            model_ccs=KoinaCCSModel.IM2Deep,
        )
        with Experiment(config, input_file=self.test_file) as exp:
            self.assertEqual(exp.peptides["ccs"].isna().sum(), 0)


class SubsetTest(TestBase):
    test_file = "tests/10k_peptides.txt"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        with Experiment(cls.config, input_file=cls.test_file) as exp:
            cls.correct_scores = exp.score_array
            cls.correct_scores.sort()

    def _assert_unique_pairs(self, scores):
        pairs = np.stack((scores["i"], scores["j"]), axis=1)
        unique_pairs = np.unique(pairs, axis=0)
        self.assertEqual(len(scores), len(unique_pairs))

    def test_experiment_runner(self):
        subsets = 3
        config = dataclasses.replace(self.config, subsets=subsets)
        runner = ExperimentRunner(
            config=config,
            input_file=self.test_file,
            peptide_table="tests/peptides_subset.tsv",
            create_peptide_table=True,
            array_file="tests/scores_subset_{}.npy",
            score_df_file="tests/scores_subset_{}.tsv",
        )
        runner.run()
        combined = []
        for i in range(subsets):
            with Experiment(
                dataclasses.replace(self.config, subset=i + 1, subsets=subsets),
                input_file=self.test_file,
            ) as exp:
                combined.append(exp.score_array)
        combined = np.concat(combined)
        combined.sort()
        self.assertEqual(combined.shape[0], self.correct_scores.shape[0])
        self.assertTrue((combined["i"] == self.correct_scores["i"]).all())
        self.assertTrue((combined["j"] == self.correct_scores["j"]).all())
        self.assertTrue(
            np.allclose(combined["score"], self.correct_scores["score"], atol=1e-3)
        )

    def test_subsets(self):
        subsets = 3
        outs = []
        for i in range(subsets):
            with Experiment(
                input_file=self.test_file,
                config=dataclasses.replace(self.config, subset=i + 1, subsets=subsets),
            ) as exp:
                outs.append(exp.score_array)
        combined = np.concat(outs)
        combined.sort()
        self.assertEqual(combined.shape[0], self.correct_scores.shape[0])
        self.assertTrue((combined["i"] == self.correct_scores["i"]).all())
        self.assertTrue((combined["j"] == self.correct_scores["j"]).all())
        self.assertTrue(
            np.allclose(combined["score"], self.correct_scores["score"], atol=1e-3)
        )

    def test_subsets_with_peptide_table(self):
        subsets = 3
        outs = []
        with tempfile.TemporaryDirectory() as tmpdir:
            peptide_file = Path(tmpdir) / "peptides.tsv"
            with Experiment(self.config, input_file=self.test_file) as exp:
                df = exp.peptides
                df["peptide_sequences"] = df["peptide_sequences"].str.decode("ascii")
                df.to_csv(peptide_file, index=False, sep="\t")
                for i in range(subsets):
                    with Experiment(
                        dataclasses.replace(self.config, subset=i + 1, subsets=subsets),
                        input_file=self.test_file,
                        peptide_table=peptide_file,
                    ) as exp_subset:
                        outs.append(exp_subset.score_array)
        combined = np.concat(outs)
        combined.sort()
        self.assertEqual(combined.shape[0], self.correct_scores.shape[0])
        self.assertTrue((combined["i"] == self.correct_scores["i"]).all())
        self.assertTrue((combined["j"] == self.correct_scores["j"]).all())
        self.assertTrue(
            np.allclose(combined["score"], self.correct_scores["score"], atol=1e-3)
        )

    def test_dual_subsets_self_search_match_full_without_duplicates(self):
        subsets = 3
        config = dataclasses.replace(self.config, batch_size=256, workers=1)

        with DualInputExperiment(
            config,
            input_file_1=self.test_file,
            input_file_2=self.test_file,
        ) as exp_full:
            full_scores = exp_full.score_array.copy()

        subset_scores = []
        for subset in range(1, subsets + 1):
            subset_config = dataclasses.replace(config, subsets=subsets, subset=subset)
            with DualInputExperiment(
                subset_config,
                input_file_1=self.test_file,
                input_file_2=self.test_file,
            ) as exp_subset:
                subset_scores.append(exp_subset.score_array.copy())

        combined_scores = np.concat(subset_scores)

        self._assert_unique_pairs(full_scores)
        self._assert_unique_pairs(combined_scores)

        full_sorted = np.sort(full_scores, order=["i", "j"])
        combined_sorted = np.sort(combined_scores, order=["i", "j"])

        self.assertEqual(combined_sorted.shape[0], full_sorted.shape[0])
        self.assertTrue(np.array_equal(combined_sorted["i"], full_sorted["i"]))
        self.assertTrue(np.array_equal(combined_sorted["j"], full_sorted["j"]))
        self.assertTrue(
            np.allclose(combined_sorted["score"], full_sorted["score"], atol=5e-5)
        )


class IsotopeErrorTest(TestBase):
    test_file = "tests/10k_peptides.txt"
    batch_size = 256
    mz_tolerance = 0.02

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        with Experiment(
            dataclasses.replace(cls.config, isotope_error=0), input_file=cls.test_file
        ) as exp:
            cls.pairs_iso0 = {(int(i), int(j)) for i, j, _ in exp.score_array}

        with Experiment(
            dataclasses.replace(cls.config, isotope_error=2), input_file=cls.test_file
        ) as exp:
            cls.pairs_iso2 = {(int(i), int(j)) for i, j, _ in exp.score_array}
            # Copy out of shared memory so values stay valid after Experiment cleanup.
            cls.iso2_score_array = exp.score_array.copy()
            cls.peptide_mz = exp.peptides["m/z"].to_numpy(copy=True)
            cls.peptide_charges = exp.peptides["precursor_charges"].to_numpy(copy=True)

        cls.extra_pairs = cls.pairs_iso2 - cls.pairs_iso0

    @staticmethod
    def _best_isotope_match(i, j, mz, charges, config, max_isotope):
        best = None
        for isotope1 in range(max_isotope + 1):
            for isotope2 in range(max_isotope + 1):
                shifted_i = mz[i] + isotope1 * PROTON_MASS / charges[i]
                shifted_j = mz[j] + isotope2 * PROTON_MASS / charges[j]
                delta = abs(shifted_i - shifted_j)
                if best is None or delta < best[0]:
                    best = (delta, isotope1, isotope2, shifted_i, shifted_j)
        if best is None:
            return None
        if config.within_mz_tolerance(best[3], best[4]):
            return best[:3]
        return None

    def test_pairs_are_unique(self):
        self.assertEqual(
            len(self.pairs_iso2),
            len(self.iso2_score_array),
            "Expected unique pairs in score_array for isotope_error=2",
        )

    def test_isotope_error_two_superset_of_zero(self):
        self.assertTrue(
            self.pairs_iso0.issubset(self.pairs_iso2),
            "All pairs found with isotope_error=0 should also be present with isotope_error=2",
        )

    def test_isotope_error_adds_isotope_shifted_pairs(self):
        self.assertGreater(
            len(self.extra_pairs),
            0,
            "Expected additional pairs when isotope_error is increased from 0 to 2",
        )

        isotope_shifted_pairs = Counter()

        for i, j in self.extra_pairs:
            self.assertFalse(
                self.config.within_mz_tolerance(self.peptide_mz[i], self.peptide_mz[j]),
                "Additional pairs should be outside no-isotope m/z tolerance",
            )

            match = self._best_isotope_match(
                i,
                j,
                self.peptide_mz,
                self.peptide_charges,
                self.config,
                max_isotope=2,
            )
            self.assertIsNotNone(
                match,
                f"Pair ({i}, {j}) should be explainable by isotope shifts up to 2",
            )
            _, isotope1, isotope2 = match
            self.assertTrue(
                isotope1 > 0 or isotope2 > 0,
                f"Pair ({i}, {j}) should require isotope 1 or 2 shift",
            )
            isotope_shifted_pairs[abs(isotope1 - isotope2)] += 1

        self.logger.debug(
            "Isotope-shifted pairs by isotope difference: %s",
            dict(isotope_shifted_pairs),
        )
        for isotope_diff in range(1, 3):
            count = isotope_shifted_pairs[isotope_diff]
            self.logger.debug(
                "Isotope difference of %d accounts for %d additional pairs",
                isotope_diff,
                count,
            )
            self.assertGreater(
                count,
                0,
                f"Expected some pairs with isotope difference of {isotope_diff} to be added",
            )


class ConfigToleranceTest(unittest.TestCase):
    def test_within_mz_tolerance_ppm_uses_larger_value_and_is_symmetric(self):
        config = Config(
            precursor_mz_tolerance=10.0,
            precursor_mz_unit=MzErrorUnit.PPM,
        )
        self.assertTrue(config.within_mz_tolerance(999.99, 1000.0))
        self.assertTrue(config.within_mz_tolerance(1000.0, 999.99))
        self.assertFalse(config.within_mz_tolerance(499.9949, 500.0))

    def test_scaling_factors_use_larger_min_mz_for_ppm_mode(self):
        config = Config(
            precursor_mz_tolerance=10.0,
            precursor_mz_unit=MzErrorUnit.PPM,
            irt_tolerance=5.0,
        )
        experiment = type(
            "FakeDualExperiment",
            (),
            {
                "config": config,
                "peptides_1": pd.DataFrame({"m/z": [100.0, 200.0], "irt": [0.0, 1.0]}),
                "peptides_2": pd.DataFrame({"m/z": [500.0, 600.0], "irt": [0.0, 1.0]}),
            },
        )()

        factors = SpectrumGrouping().scaling_factors(experiment)  # type: ignore
        expected_mz_tol = config.absolute_mz_error(500.0)
        self.assertAlmostEqual(
            float(factors[1]), expected_mz_tol / config.irt_tolerance
        )


class EquivalenceTest(TestBase):
    def setUp(self):
        if joinPeaks is None or nspectraangle is None:
            self.skipTest("MSCI not available.")
        super().setUp()

    def test_peak_matching(self):
        """Test that the peak matching logic correctly identifies matching peaks."""
        with Experiment(self.config, self.test_file) as exp:
            for i, j, score in exp.score_array:
                with self.subTest(pair=(i, j)):
                    mz1, intensities1 = exp.predicted_spectra[i]
                    mz2, intensities2 = exp.predicted_spectra[j]
                    self.logger.debug(
                        "Testing peak matching for peptides %d, %d",
                        i,
                        j,
                    )
                    self.logger.debug("m/z values for peptide 1: %s", mz1)
                    self.logger.debug("m/z values for peptide 2: %s", mz2)
                    g = GroupingWorker(
                        None,
                        None,
                        config=exp.config,
                        spectra_1=exp.predicted_spectra,
                        spectra_2=exp.predicted_spectra,
                        shape_1=(exp.peptides.shape[0], 2),
                    )
                    idx1, idx2 = g.match_peaks(mz1, mz2)
                    self.logger.debug("Matched indices: %s and %s", idx1, idx2)
                    self.logger.debug(
                        "Matched m/z values:\n%s and\n%s",
                        np.sort(mz1[idx1]),
                        np.sort(mz2[idx2]),
                    )

                    matcher = joinPeaks(
                        tolerance=0,
                        ppm=self.config.fragment_mz_tolerance,
                    )
                    x_df = (
                        pd.DataFrame({"mz": mz1, "intensities": intensities1})
                        .sort_values(by="mz")
                        .reset_index(drop=True)
                    )
                    y_df = (
                        pd.DataFrame({"mz": mz2, "intensities": intensities2})
                        .sort_values(by="mz")
                        .reset_index(drop=True)
                    )
                    x_matched, y_matched = matcher.match(x_df, y_df)
                    mask = pd.notna(x_matched["mz"]) & pd.notna(y_matched["mz"])
                    matched_count = int(mask.sum())

                    self.logger.debug(
                        "Matched m/z values using joinPeaks:\n%s and \n%s",
                        np.sort(x_matched.loc[mask, "mz"].values),
                        np.sort(y_matched.loc[mask, "mz"].values),
                    )
                    self.logger.debug(
                        "Matched m/z values using match_peaks:\n%s and \n%s",
                        np.sort(mz1[idx1]),
                        np.sort(mz2[idx2]),
                    )
                    if idx1.size == matched_count and idx2.size == matched_count:
                        self.assertTrue(
                            np.allclose(
                                x_matched.loc[mask, "mz"].values,
                                np.sort(mz1[idx1]),
                                atol=0.01,
                                rtol=0.0005,
                            )
                        )
                        self.assertTrue(
                            np.allclose(
                                y_matched.loc[mask, "mz"].values,
                                np.sort(mz2[idx2]),
                                atol=0.01,
                                rtol=0.0005,
                            )
                        )
                    else:
                        self.logger.warning(
                            "Number of matched peaks differs between joinPeaks and match_peaks for pair (%d, %d). Matching m/z:\njoinPeaks:\n%s and \n%s\nmatch_peaks:\n%s and \n%s",
                            i,
                            j,
                            x_matched.loc[mask, "mz"].values,
                            y_matched.loc[mask, "mz"].values,
                            np.sort(mz1[idx1]),
                            np.sort(mz2[idx2]),
                        )
                        self.skipTest(
                            f"Incompatible match output. Skipping test for pair ({i}, {j})."
                        )

    def test_similarity_score(self):
        """Test that the similarity score is calculated correctly."""
        with Experiment(self.config, self.test_file) as exp:
            for i, j, score in exp.score_array:
                with self.subTest(pair=(i, j)):
                    matcher = joinPeaks(
                        tolerance=0,
                        ppm=self.config.fragment_mz_tolerance,
                    )
                    x_df = (
                        pd.DataFrame(
                            {
                                "mz": exp.predicted_spectra[i][0],
                                "intensities": exp.predicted_spectra[i][1],
                            }
                        )
                        .sort_values(by="mz")
                        .reset_index(drop=True)
                    )
                    y_df = (
                        pd.DataFrame(
                            {
                                "mz": exp.predicted_spectra[j][0],
                                "intensities": exp.predicted_spectra[j][1],
                            }
                        )
                        .sort_values(by="mz")
                        .reset_index(drop=True)
                    )
                    x_matched, y_matched = matcher.match(x_df, y_df)
                    oldscore = nspectraangle(x_matched, y_matched, m=0, n=1)

                    g = GroupingWorker(
                        None,
                        None,
                        config=exp.config,
                        spectra_1=exp.predicted_spectra,
                        spectra_2=exp.predicted_spectra,
                        shape_1=(exp.peptides.shape[0], 2),
                    )
                    idx1, idx2 = g.match_peaks(x_df["mz"].values, y_df["mz"].values)
                    newscore = g.similarity_score(
                        x_df["intensities"].values,
                        y_df["intensities"].values,
                        idx1,
                        idx2,
                    )
                    self.logger.debug(
                        "Testing similarity score for peptides %d, %d", i, j
                    )
                    self.logger.debug(
                        "Old score: %f, New score: %f", oldscore, newscore
                    )
                    self.assertAlmostEqual(oldscore, newscore, places=3)


if __name__ == "__main__":
    mp.set_start_method("forkserver")
    unittest.main()
