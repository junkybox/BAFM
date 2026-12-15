import itertools
import unittest
from unittest.mock import patch

import numpy as np

from bafm.counterfactual import RayCache, plan_bounds, utility_preferences
from classes.env.sensor import sensor_work


def sensor_visibility(source, poses, radius):
    output = np.full(source.shape,127,dtype=np.int64)
    for pose in poses:
        sensor_work(np.asarray(pose,dtype=np.int64),radius,output,source)
    return output == 255


class CounterfactualTests(unittest.TestCase):
    def test_exact_sensor_random_maps_and_corners(self):
        rng = np.random.default_rng(1203)
        for shape in ((1,1),(6,9),(12,7)):
            for radius in (.1,.5,1.,2.5,4.7,12.):
                world = rng.choice([1,255],size=shape,p=[.3,.7])
                poses = [(0,0),(shape[1]-1,shape[0]-1),(shape[1]//2,shape[0]//2)]
                cache = RayCache(shape,radius)
                with self.subTest(shape=shape,radius=radius):
                    np.testing.assert_array_equal(cache.visible_free(world,poses),
                                                  sensor_visibility(world,poses,radius))

    def test_actual_fifty_cell_sensor_range(self):
        rng = np.random.default_rng(91)
        world = rng.choice([1,255],size=(110,120),p=[.03,.97])
        poses = [(60,50),(2,108)]
        cache = RayCache(world.shape,50.)
        np.testing.assert_array_equal(cache.visible_free(world,poses),
                                      sensor_visibility(world,poses,50.))

    def test_unknown_completion_exact(self):
        rng = np.random.default_rng(9)
        partial = rng.choice([1,127,255],size=(10,12))
        poses = [(2,3),(8,7)]
        cache = RayCache(partial.shape,5.5)
        for optimistic,fill in ((False,1),(True,255)):
            complete = np.where(partial==127,fill,partial)
            np.testing.assert_array_equal(cache.visible_free(partial,poses,optimistic),
                                          sensor_visibility(complete,poses,5.5))

    def test_endpoint_excluded(self):
        world = np.full((10,10),255)
        view = RayCache(world.shape,3.).visible_free(world,[(2,4)])
        self.assertFalse(view[4,5])
        self.assertTrue(view[4,4])

    def test_exhaustive_bounds_and_contraction(self):
        historical = np.full((8,9),255,dtype=np.int64)
        unknown = [(3,3),(4,3),(5,3),(3,4)]
        for x,y in unknown: historical[y,x] = 127
        plans = [[(1,3)],[(2,5)],[(1,3),(2,5)],[(1,3),(1,3)]]
        cache = RayCache(historical.shape,4.)
        prior = plan_bounds(historical,historical,plans,.2,cache)
        for bits in itertools.product((1,255),repeat=len(unknown)):
            world = historical.copy()
            for (x,y),v in zip(unknown,bits): world[y,x] = v
            observed = historical.copy()
            sensor_work(np.array([2,5]),4.,observed,world)
            bounds = plan_bounds(historical,observed,plans,.2,cache)
            truth = np.asarray([np.count_nonzero(sensor_visibility(world,p,4.) & (historical==127))
                                for p in plans])*.2**2
            self.assertTrue(np.all(bounds[:,0] <= truth+1e-12))
            self.assertTrue(np.all(truth <= bounds[:,1]+1e-12))
            self.assertTrue(np.all(bounds[:,0] >= prior[:,0]-1e-12))
            self.assertTrue(np.all(bounds[:,1] <= prior[:,1]+1e-12))
            np.testing.assert_array_equal(bounds[0],bounds[3])

    def test_observed_cells_not_automatically_credited(self):
        historical = np.full((20,20),255,dtype=np.int64)
        historical[17,17] = 127
        observed = historical.copy(); observed[17,17] = 255
        bounds = plan_bounds(historical,observed,[[(2,2)]],.4,RayCache(historical.shape,3.))
        np.testing.assert_array_equal(bounds,[[0.,0.]])

    def test_units_unique_pose_reuse_and_lru(self):
        historical = np.full((10,10),255,dtype=np.int64)
        historical[4,4] = 127
        observed = historical.copy(); observed[4,4] = 255
        cache = RayCache(historical.shape,4.,max_entries=2)
        plans = [[(2,4)],[(2,4),(2,4)],[(2,4),(2,5)]]
        with patch.object(cache,'_single',wraps=cache._single) as single:
            bounds = plan_bounds(historical,observed,plans,.5,cache)
            self.assertEqual(single.call_count,4)  # 2 unique poses x 2 completions
        np.testing.assert_array_equal(bounds,[[.25,.25]]*3)
        cache.visible_free(observed,[(2,4)])
        cache.visible_free(observed,[(2,6)])
        self.assertEqual(list(cache._cache),[(2,4),(2,6)])

    def test_reject_invalid_maps_plans_and_monotonicity(self):
        historical = np.full((6,6),255,dtype=np.int64)
        historical[4,4] = 127
        cache = RayCache(historical.shape,3.)
        for changed in (1,127):
            observed = historical.copy(); observed[2,2] = changed
            with self.assertRaises(ValueError): plan_bounds(historical,observed,[[(1,1)]],1.,cache)
        for plans in ([],[[]],[[(4,4)]],[[(6,2)]],[[(1.1,2)]],[[(np.nan,2)]],None):
            with self.subTest(plans=plans), self.assertRaises(ValueError):
                plan_bounds(historical,historical,plans,1.,cache)
        for value in (0.,-1.,np.nan,np.inf,True):
            with self.assertRaises(ValueError): plan_bounds(historical,historical,[[(1,1)]],value,cache)
        for bad in (np.zeros((6,6)),np.ones((5,6)),np.full((6,6),np.nan),historical.astype(complex)):
            with self.assertRaises(ValueError): cache.visible_free(bad,[(1,1)])

    def test_invalid_cache_and_visibility_inputs(self):
        for shape in ((0,2),(2.5,2),(True,2),(2,)):
            with self.assertRaises(ValueError): RayCache(shape,3.)
        for radius in (0.,-1.,np.nan,np.inf,True):
            with self.assertRaises(ValueError): RayCache((2,2),radius)
        for entries in (0,-1,1.2,True):
            with self.assertRaises(ValueError): RayCache((2,2),1.,entries)
        cache = RayCache((2,2),1.)
        with self.assertRaises(ValueError): cache.visible_free(np.full((2,2),255),[(0,0)],1)

    def test_known_map_empty_gain(self):
        known = np.full((3,3),255)
        np.testing.assert_array_equal(plan_bounds(known,known,[[(1,1)]],1.,RayCache((3,3),2.)),[[0,0]])

    def test_utility_preferences_strict_margin_and_costs(self):
        bounds = [[10,12],[1,2],[10,10]]
        preferred = utility_preferences(bounds,[1,0,0],gain_weight=1.)
        expected = np.array([[False,True,False],[False,False,False],[False,True,False]])
        np.testing.assert_array_equal(preferred,expected)
        self.assertFalse(utility_preferences([[2,2],[1,1]],[0,0],1.,margin=1.)[0,1])
        self.assertTrue(utility_preferences([[0,10],[0,10]],[0,1],gain_weight=0.)[0,1])

    def test_reject_invalid_utility_inputs(self):
        for bounds,costs in (([[2,1]],[0]),([[-1,2]],[0]),([[0,np.inf]],[0]),
                             ([[0,1]],[-1]),([[0,1]],[np.nan]),([[0,1]],[0,1]),([],[])):
            with self.assertRaises(ValueError): utility_preferences(bounds,costs)
        for weight in (-1,np.nan,np.inf,True):
            with self.assertRaises(ValueError): utility_preferences([[0,1]],[0],gain_weight=weight)
        for margin in (-1,np.nan,np.inf,True):
            with self.assertRaises(ValueError): utility_preferences([[0,1]],[0],margin=margin)


if __name__ == '__main__': unittest.main()
