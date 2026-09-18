"""Frozen frontier identities, evidence reconstruction, and test-data gates."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'experiments/content_routing'
sys.path.insert(0, str(DIRECTORY))
SPEC = importlib.util.spec_from_file_location('frontier_audit', DIRECTORY/'run_frontier_audit.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
sys.path.pop(0)


class FrontierAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = audit.load_bundle()

    def test_bundled_episode_scores_intervals_and_fixed_identities(self):
        with contextlib.redirect_stdout(io.StringIO()):
            audit.verify_bundle(self.bundle)
        self.assertEqual([s['selection']['Hd'] for s in self.bundle['selections']],
                         [64,128,512,2048,8192])
        self.assertEqual([s['selection']['checkpoint'] for s in self.bundle['selections']],
                         [12000,12000,12000,12000,10000])

    def test_plot_data_keeps_validation_and_frozen_widths_separate_from_test(self):
        scaling = json.loads((DIRECTORY/'data/plot_data.json').read_text())['resource_scaling']
        selections = self.bundle['selections']
        self.assertEqual(scaling['R'], [s['selection']['R'] for s in selections])
        self.assertEqual(scaling['mamba2_Hd'], [s['selection']['Hd'] for s in selections])
        for field, section, key in (
            ('mamba2_selection_score', 'original_validation', 'selected_score'),
            ('mamba2_reproduced_selection_score', 'reproduced_validation', 'selected_score'),
            ('mamba2_score', 'independent_test', 'score'),
            ('mamba2_test_ci95', 'independent_test', 'confidence_interval_95'),
        ):
            self.assertEqual(scaling[field], [s[section][key] for s in selections])
        self.assertEqual(scaling['mamba2_fresh_confirmed'],
                         [s['independent_test']['score'] >= .8 for s in selections])

    def test_joint_episode_bootstrap_is_pooled_not_mean_of_ratios(self):
        numerator, denominator = np.array([.2,.7,1.2]), np.array([1.,2.,5.])
        score, ci = audit.score_and_ci(numerator, denominator, 11, replicates=300)
        ids = np.random.default_rng(11).integers(0,3,(300,3))
        draws = 1-numerator[ids].sum(1)/denominator[ids].sum(1)
        self.assertEqual(score, 1-numerator.sum()/denominator.sum())
        self.assertNotEqual(score, float((1-numerator/denominator).mean()))
        np.testing.assert_array_equal(ci, np.quantile(draws,[.025,.975]))

    def test_masked_full_metrics_reconstruct_release_score(self):
        rng = np.random.default_rng(18)
        outputs = rng.standard_normal((3,8,11)).astype(np.float32)
        oracle = rng.uniform(.1,.9,(3,8))
        mask = np.ones((3,8),dtype=bool)
        mask[:,:2] = False
        bank = {'arrived': mask, 'targets': rng.integers(0,2,(3,8)).astype(np.float32),
                'src_arm': rng.integers(0,10,(3,8)), 'R_arms': 10}
        metrics,num,den,counts = audit.metrics_and_terms(outputs,bank,oracle)
        expected = audit.experiment.capability_score(oracle,outputs[...,0],mask)
        self.assertEqual(metrics['predictive_F_scored'],expected)
        self.assertAlmostEqual(1-num.sum()/den.sum(),expected,places=14)
        np.testing.assert_array_equal(counts,[6,6,6])
        changed = outputs.copy()
        changed[:,:2] = 1000
        self.assertEqual(metrics,audit.metrics_and_terms(changed,bank,oracle)[0])

    def test_threshold_changes_fail_even_within_numeric_tolerance(self):
        checks = audit.compare({'predictive_F_scored':.799999},
                               {'predictive_F_scored':.800001},
                               {'predictive_F_scored':{'atol':.0001,'rtol':0}})
        self.assertTrue(checks['predictive_F_scored']['passed'])
        self.assertFalse(checks['threshold_classification']['passed'])

    def test_no_test_before_all_five_histories_pass_and_weights_match(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(audit,'source_hashes',return_value={'synthetic':'fixture'}):
            output = Path(tmp)
            for index,item in enumerate(self.bundle['selections']):
                folder = output/f'selection_{index}'
                folder.mkdir()
                (folder/'checkpoint.pt').write_bytes(b'synthetic gate fixture, not weights')
                step = item['selection']['checkpoint']
                record = {'status':'reproduction_passed','selection':item['selection'],'step':step,
                          'source_hashes':{'synthetic':'fixture'},
                          'checkpoint_sha256':audit.sha256(folder/'checkpoint.pt'),
                          'validation':{k:v for k,v in item['original_validation']['history'].items() if int(k)<=step},
                          'training':{k:v for k,v in item['original_validation']['training_history'].items() if int(k)<=step}}
                audit.write_json(folder/'reproduction.json',record)
                if index<4:
                    with self.assertRaises(FileNotFoundError):
                        audit.require_reproductions(self.bundle,output)
            records = audit.require_reproductions(self.bundle,output)
            self.assertEqual(len(records),5)
            record = copy.deepcopy(records[2])
            record['validation']['1000']['predictive_F_scored'] += .01
            audit.write_json(output/'selection_2/reproduction.json',record)
            with self.assertRaisesRegex(ValueError,'diagnostics'):
                audit.require_reproductions(self.bundle,output)
            audit.write_json(output/'selection_2/reproduction.json',records[2])
            (output/'selection_2/checkpoint.pt').write_bytes(b'changed synthetic bytes')
            with self.assertRaisesRegex(ValueError,'unverified'):
                audit.require_reproductions(self.bundle,output)
            audit.write_json(output/'STOP.json',{'synthetic':True})
            with self.assertRaisesRegex(RuntimeError,'prohibited'):
                audit.require_reproductions(self.bundle,output)

    def test_no_overwriting_an_existing_test_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'test_attempt.json'
            audit.write_json(path,{'synthetic':True},exclusive=True)
            with self.assertRaises(FileExistsError):
                audit.write_json(path,{'synthetic':False},exclusive=True)
            self.assertTrue(json.loads(path.read_text())['synthetic'])


if __name__ == '__main__':
    unittest.main()
