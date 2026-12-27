import unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np

from src.temporal import Search, clauses, ordered, onset, bend_score, reach_score


class TemporalTests(unittest.TestCase):
    def test_order(self):
        self.assertEqual(clauses("After rain, show sunlight."), ("show sunlight","after","rain"))
        self.assertEqual(clauses("Show sunlight before rain."), ("show sunlight","before","rain"))
        self.assertEqual(ordered(np.arange(3),1,"before").tolist(), [True,False,False])
        self.assertEqual(ordered(np.arange(3),1,"after").tolist(), [False,False,True])

    def test_onset(self):
        a = np.zeros((10,160,160,3),dtype=np.uint8)
        a[5:] = 99
        self.assertEqual(onset(a).argmax(),5)

    def test_posture_and_reach(self):
        a = np.full((11,160,160,3),200,dtype=np.uint8)
        a[3:8,68:99] = 20
        self.assertEqual(bend_score(a).argmax(),5)
        self.assertGreater(reach_score(a)[4],reach_score(a)[0])

    def test_same_video_arbitrary_ids_and_cache(self):
        frames = [dict(video_id=v,frame_idx=i,time_s=i) for v in ('north','south') for i in range(3)]
        data = SimpleNamespace(metadata={'frames':frames},index_dir=Path('.'),
                               embeddings=np.array([[1,0],[0,1],[.8,.6],[0,1],[0,1],[0,1]]))
        encoder = SimpleNamespace(encode_texts=lambda texts: np.eye(2,dtype='f'))
        engine = Search(data,encoder)
        for key in ['abc','xyz']:
            result,trace = engine.query(dict(id=key,text='Find sunshine after rain'))
            self.assertEqual((result['id'],result['video_id'],result['time_s']),(key,'north',2))
        self.assertEqual(engine.encode.cache_info().hits,1)
        self.assertEqual(engine.query(dict(id='other',text='Find sunshine before rain'))[0]['time_s'],0)
