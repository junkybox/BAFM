import unittest
from collections import Counter
import torch
from bafm.distributed import global_batches, local_batch


class DistributedBatchTests(unittest.TestCase):
    def test_exact_once_and_matching_shapes(self):
        rows=[{'features':torch.randn(n,8),'sequence':torch.arange(min(n,3))} for n in [1,2,2,3,3,3,3,3,5]]
        batches=global_batches(rows,2,2,19)
        self.assertEqual(batches,global_batches(rows,2,2,19))
        seen=Counter()
        for indices,count in batches:
            valid=0
            for rank in range(2):
                x,s,w=local_batch(rows,indices,count,rank,2,'cpu')
                self.assertEqual(x.shape[0],2)
                self.assertEqual(s.shape[0],2)
                valid+=int(w.sum())
                for i,weight in zip(indices[rank*2:rank*2+2],w.tolist()):
                    if weight:seen[i]+=1
            self.assertEqual(valid,count)
        self.assertEqual(seen,Counter(range(len(rows))))

    def test_global_batches_independent_of_world_for_same_capacity(self):
        rows=[{'features':torch.randn(4,8),'sequence':torch.tensor([0,1])} for _ in range(11)]
        self.assertEqual(global_batches(rows,4,1,7),global_batches(rows,2,2,7))


if __name__=='__main__':unittest.main()
