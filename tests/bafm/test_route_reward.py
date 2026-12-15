import unittest
import numpy as np
import torch
from bafm.belief import Belief
from bafm.config import load
from bafm.reward import RewardModel, score_sequences


class RouteRewardTests(unittest.TestCase):
    def test_charge_first_route_without_double_counting_edge(self):
        b=Belief(np.zeros((2,8),dtype='float32'),np.zeros((2,2)),
                 np.array([[0,4,12],[4,0,8],[12,8,0]]),[[],[]],[set(),set()],
                 np.array([[100,4,4,0,0],[100,4,4,0,0]],dtype='float32'))
        cfg=load(); seq=torch.tensor([[0],[1]]); r=RewardModel()
        original,_=score_sequences(b,seq,r,cfg)
        cfg['route_cost']=1
        corrected,_=score_sequences(b,seq,r,cfg)
        self.assertAlmostEqual(float(corrected[0]),float(original[0]),places=6)
        self.assertAlmostEqual(float(original[1]-corrected[1]),8*.11,places=6)

    def test_gain_model_keeps_known_cost(self):
        model=RewardModel(gain_only=True);model.ready=True;model.beta[-1]=3.
        x=torch.zeros(2,8)
        mean,_=model.predict(x,torch.zeros(2),torch.tensor([1.,5.]))
        torch.testing.assert_close(mean,torch.tensor([2.,-2.]))
        model.beta[-1]=-4.
        mean,_=model.predict(x,torch.zeros(2),torch.tensor([1.,5.]))
        torch.testing.assert_close(mean,torch.tensor([-1.,-5.]))
