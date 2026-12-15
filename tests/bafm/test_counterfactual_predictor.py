import copy
import unittest

import numpy as np
import torch

from bafm.counterfactual_predictor import (FEATURE_VERSION, GAIN_SCALE, SCALAR_DIM,
                                         GainPredictor, extract_inputs, feedback_loss)


def batch_fixture(device='cpu'):
    return {'valid':torch.ones((2,3),dtype=torch.bool,device=device),
            'executed_mask':torch.tensor([[1,0,0],[1,0,0]],dtype=torch.bool,device=device),
            'executed_gain':torch.tensor([[20.,float('nan'),float('nan')],
                                          [30.,float('nan'),float('nan')]],device=device),
            'prior_upper':torch.full((2,3),100.,device=device),
            'posterior_bounds':torch.tensor([[[20.,20.],[20.,50.],[70.,90.]],
                                             [[30.,30.],[0.,100.],[20.,40.]]],device=device),
            'costs':torch.tensor([[0.,.1,.2],[.1,.2,.3]],device=device),
            'feedback_valid':torch.ones(2,dtype=torch.bool,device=device),
            'gain_weight':.01}


class CounterfactualPredictorTests(unittest.TestCase):
    def test_area_features_preserve_thin_wall_and_inputs(self):
        historical = np.full((101,101),255,dtype=np.int64)
        historical[:,51] = 1
        historical[:,80:] = 127
        before = historical.copy()
        patches,scalars = extract_inputs(historical,[[50,50]],[50,50],1.,50.,[2.],[[0.,100.]])
        self.assertEqual(FEATURE_VERSION,'occupancy_area_v1')
        self.assertEqual(patches.shape,(1,3,33,33))
        self.assertEqual(scalars.shape,(1,SCALAR_DIM))
        self.assertEqual(patches.dtype,np.float32)
        np.testing.assert_allclose(patches.sum(axis=1),1.,atol=1e-6)
        self.assertGreater(float(patches[0,1].sum()),0.)
        self.assertTrue(np.any((patches[0,1] > 0) & (patches[0,1] < 1)))
        np.testing.assert_allclose(scalars[0],[0.,0.,0.,.02,0.,1.,2.5,1.])
        patches[:]=0; scalars[:]=0
        np.testing.assert_array_equal(historical,before)

    def test_outside_crop_is_occupied(self):
        historical = np.full((5,5),255,dtype=np.int64)
        patches,_ = extract_inputs(historical,[[0,0]],[0,0],1.,4.,[0.],[[0.,0.]])
        self.assertEqual(float(patches[0,1,0,0]),1.)
        self.assertEqual(float(patches[0,0,-1,-1]),1.)
        np.testing.assert_allclose(patches.sum(1),1.,atol=1e-6)

    def test_feature_rejects_unknown_pose_and_invalid_inputs(self):
        historical = np.full((5,5),255,dtype=np.int64); historical[1,1]=127
        with self.assertRaises(ValueError): extract_inputs(historical,[[1,1]],[2,2],1.,2.,[0.],[[0.,1.]])
        for kwargs in ({'cell_size':0.},{'sensor_range_m':np.inf},{'costs':[np.nan]},
                       {'prior_bounds':[[2.,1.]]},{'poses_cells':[[1.2,2.]]}):
            args=dict(observed_map=historical,poses_cells=[[2,2]],location_cell=[2,2],
                      cell_size=1.,sensor_range_m=2.,costs=[0.],prior_bounds=[[0.,1.]])
            args.update(kwargs)
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError): extract_inputs(**args)

    def check_model(self,device):
        torch.manual_seed(123)
        model=GainPredictor(hidden=8).to(device)
        patches=torch.rand(2,3,3,33,33,device=device)
        scalars=torch.rand(2,3,SCALAR_DIM,device=device)
        upper=torch.tensor([[100.,0.,30.],[10.,50.,20.]],device=device)
        prediction=model(patches,scalars,upper)
        self.assertEqual(prediction.shape,(2,3))
        self.assertEqual(prediction.device,upper.device)
        self.assertTrue(torch.all((prediction>=0)&(prediction<=upper)))
        self.assertEqual(float(prediction[0,1]),0.)
        flat=model(patches.flatten(0,1),scalars.flatten(0,1),upper.flatten())
        torch.testing.assert_close(prediction.flatten(),flat)
        (prediction/GAIN_SCALE).sum().backward()
        gradients=[p.grad for p in model.parameters()]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
        self.assertGreater(sum(float(g.abs().sum()) for g in gradients),0.)

    def test_cpu_shapes_bounds_and_gradients(self): self.check_model('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda0_shapes_bounds_and_gradients(self):
        self.check_model('cuda:0')
        prediction=torch.tensor([[10.,80.,50.],[20.,60.,80.]],device='cuda:0',requires_grad=True)
        loss=feedback_loss(prediction,batch_fixture('cuda:0'),'pairwise')
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_losses_mask_padding_invariance(self):
        base=batch_fixture()
        values=torch.tensor([[10.,80.,50.],[20.,60.,80.]])
        padded=copy.deepcopy(base)
        for key in ('valid','executed_mask'):
            padded[key]=torch.cat((base[key],torch.zeros((2,2),dtype=torch.bool)),dim=1)
        for key in ('executed_gain','prior_upper','costs'):
            padded[key]=torch.cat((base[key],torch.full((2,2),float('nan'))),dim=1)
        padded['posterior_bounds']=torch.cat((base['posterior_bounds'],torch.full((2,2,2),float('nan'))),dim=1)
        for mode in ('executed','interval','pairwise'):
            prediction=values.clone().requires_grad_()
            wide=torch.cat((values,torch.full((2,2),float('nan'))),1).requires_grad_()
            normal=feedback_loss(prediction,base,mode)
            extended=feedback_loss(wide,padded,mode)
            torch.testing.assert_close(normal,extended)
            normal.backward(); extended.backward()
            torch.testing.assert_close(prediction.grad,wide.grad[:,:3])
            torch.testing.assert_close(wide.grad[:,3:],torch.zeros(2,2))

    def test_interval_has_no_midpoint_target(self):
        batch=batch_fixture()
        batch['posterior_bounds']=torch.tensor([[[20.,20.],[20.,80.],[20.,80.]],
                                                [[30.,30.],[20.,80.],[20.,80.]]])
        prediction=torch.tensor([[20.,21.,79.],[30.,79.,21.]],requires_grad=True)
        details=feedback_loss(prediction,batch,'interval',return_details=True)
        self.assertEqual(float(details['interval']),0.)
        self.assertEqual(details['interval_count'],4)
        details['loss'].backward()
        torch.testing.assert_close(prediction.grad,torch.zeros_like(prediction))

    def test_censored_lag_keeps_executed_feedback(self):
        batch=batch_fixture(); batch['feedback_valid'][:]=False
        batch['posterior_bounds'][:]=float('nan')
        prediction=torch.zeros((2,3),requires_grad=True)
        expected=((20/100)**2+(30/100)**2)/2
        for mode in ('executed','interval','pairwise'):
            details=feedback_loss(prediction,batch,mode,return_details=True)
            self.assertAlmostEqual(float(details['loss']),expected,places=6)
            self.assertEqual(details['executed_count'],2)
            self.assertEqual(details['interval_count'],0)
            self.assertEqual(details['pair_count'],0)
        details['loss'].backward()
        self.assertTrue(torch.all(prediction.grad[:,0]<0))

    def test_pairwise_uses_utility_not_gain_order(self):
        batch={'valid':torch.ones((1,2),dtype=torch.bool),'executed_mask':torch.zeros((1,2),dtype=torch.bool),
               'executed_gain':torch.full((1,2),float('nan')),'prior_upper':torch.full((1,2),100.),
               'posterior_bounds':torch.tensor([[[20.,30.],[40.,50.]]]),'costs':torch.tensor([[0.,1.]]),
               'feedback_valid':torch.tensor([True]),'gain_weight':.01}
        prediction=torch.tensor([[20.,50.]],requires_grad=True)
        details=feedback_loss(prediction,batch,'pairwise',return_details=True)
        self.assertEqual(details['pair_count'],1)
        details['pairwise'].backward()
        self.assertLess(float(prediction.grad[0,0]),0.)
        self.assertGreater(float(prediction.grad[0,1]),0.)

    def test_snapshot_normalization_independent_of_label_count(self):
        def make(n):
            return {'valid':torch.ones((1,n),dtype=torch.bool),
                    'executed_mask':torch.zeros((1,n),dtype=torch.bool),
                    'executed_gain':torch.full((1,n),float('nan')),
                    'prior_upper':torch.full((1,n),100.),
                    'posterior_bounds':torch.tensor([[[20.,40.]]]).expand(1,n,2),
                    'feedback_valid':torch.tensor([True]),'gain_weight':.01,'costs':torch.zeros(1,n)}
        one=feedback_loss(torch.full((1,1),70.),make(1),'interval')
        many=feedback_loss(torch.full((1,10),70.),make(10),'interval')
        torch.testing.assert_close(one,many)

    def test_invalid_labels_and_floating_tolerance(self):
        batch=batch_fixture(); prediction=torch.full((2,3),50.)
        batch['executed_mask'][:]=False
        batch['feedback_valid'][:]=False
        batch['executed_gain'][:]=float('nan')
        batch['posterior_bounds'][:]=float('nan')
        details=feedback_loss(prediction,batch,'pairwise',return_details=True)
        self.assertEqual(float(details['loss']),0.)
        bad=batch_fixture(); bad['posterior_bounds'][0,1,1]=101.
        with self.assertRaisesRegex(ValueError,'posterior bounds'): feedback_loss(prediction,bad,'interval')
        bad['posterior_bounds'][0,1,1]=100.00001
        self.assertTrue(torch.isfinite(feedback_loss(prediction,bad,'interval')))
        bad['executed_gain'][0,0]=101.
        with self.assertRaisesRegex(ValueError,'executed_gain'): feedback_loss(prediction,bad,'executed')

    def test_prior_penalty_common_and_weights_configurable(self):
        batch=batch_fixture(); batch['executed_gain'][:]=float('nan'); batch['feedback_valid'][:]=False
        batch['executed_mask'][:]=False
        prediction=torch.full((2,3),110.)
        for mode in ('executed','interval','pairwise'):
            details=feedback_loss(prediction,batch,mode,alpha=0.,pair_weight=0.,return_details=True)
            self.assertAlmostEqual(float(details['prior']),.01,places=7)
            self.assertAlmostEqual(float(details['loss']),.01,places=7)
        with self.assertRaises(ValueError): feedback_loss(prediction,batch,'wrong')
        with self.assertRaises(ValueError): feedback_loss(prediction,batch,'executed',alpha=-1.)

    def test_available_nonfinite_labels_rejected(self):
        prediction=torch.full((2,3),50.)
        for name,index,mode,message in (
                ('executed_gain',(0,0),'executed','executed_gain'),
                ('posterior_bounds',(0,1,0),'interval','posterior_bounds'),
                ('costs',(0,1),'pairwise','costs')):
            with self.subTest(name=name):
                batch=batch_fixture()
                batch[name][index]=float('nan')
                with self.assertRaisesRegex(ValueError,message):
                    feedback_loss(prediction,batch,mode)


if __name__ == '__main__': unittest.main()
