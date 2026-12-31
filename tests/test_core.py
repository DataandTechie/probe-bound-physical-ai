import unittest
import numpy as np
from probebound.physics import Action,World,Limits,predict,Observation
from probebound.belief import Belief
from probebound.policy import Policy
from probebound.experiment import run_episode

class TestProbeBound(unittest.TestCase):
    def test_static_and_dynamic_friction(self):
        x,v=predict(Action(1,.15),1.,.3)
        self.assertEqual(float(x),0.)
        x,v=predict(Action(6,.1),1.,.3)
        self.assertGreater(float(x),0);self.assertGreater(float(v),0)
    def test_force_cap(self):
        with self.assertRaises(ValueError): World(1,.2).execute(Action(9,.1))
    def test_posterior_contracts(self):
        b=Belief();initial=b.entropy
        true=(1.25,.25)
        for a in [Action(4,.13),Action(7,.11),Action(5.5,.17)]:
            x,v=predict(a,*true)
            b.update(a,Observation(float(x),float(v),0.))
        self.assertLess(b.entropy,initial)
        self.assertAlmostEqual(b.w.sum(),1.)
        self.assertAlmostEqual(b.mean()[0],true[0],delta=.20)
        self.assertAlmostEqual(b.mean()[1],true[1],delta=.09)
    def test_out_of_model_observation(self):
        b=Belief(); self.assertFalse(b.update(Action(2,.1),Observation(10.,5.,10.)))
        self.assertAlmostEqual(b.w.sum(),1.)
    def test_probe_is_feasible_by_model(self):
        p=Policy();d=p.choose_probe(0.)
        self.assertIsNotNone(d.action)
        self.assertLessEqual(d.predicted_risk,Limits().risk)
        self.assertLessEqual(d.action.force,Limits().max_force)
    def test_abstention_when_beyond_goal(self):
        self.assertEqual(Policy().choose_move(.31).kind,"abstain")
    def test_reproducibility_and_truth_isolation(self):
        a=run_episode(1.2,.22,4,"active")
        b=run_episode(1.2,.22,4,"active")
        self.assertEqual(a,b)
        self.assertTrue(all(x["force"]<=8 for x in a["physics"]))
        self.assertTrue(all(x["predicted_risk"]<=Limits().risk for x in a["decisions"]))
        self.assertGreater(len(a["decisions"]),0)
if __name__=="__main__": unittest.main()
