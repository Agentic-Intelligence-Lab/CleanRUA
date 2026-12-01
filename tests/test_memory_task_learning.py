"""Protect training/evaluation separation and the sequential memory handoff."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.memory.task_learning import jobs, memory_input


class TaskLearningTest(unittest.TestCase):
    def test_learning_revisits_training_layouts_but_evaluation_never_does(self):
        planned = jobs()
        train = [j for j in planned if j['phase']=='train']
        evaluation = [j for j in planned if j['phase']=='eval']
        self.assertEqual(len(train), 12)
        self.assertEqual(len(evaluation), 12)
        train_layouts = {(j['collection'],j['layout_index']) for j in train}
        eval_layouts = {(j['collection'],j['layout_index']) for j in evaluation}
        self.assertFalse(train_layouts & eval_layouts)
        for cycle in (1,2):
            self.assertEqual({j['layout_index'] for j in train if j['cycle']==cycle},set(range(1,7)))
        for first,second in zip(evaluation[::2],evaluation[1::2]):
            self.assertEqual(first['pair'],second['pair'])
            self.assertEqual({first['condition'],second['condition']},{'empty','memory'})

    def test_memory_passes_from_previous_episode_and_final_checkpoint_only(self):
        planned = jobs()
        manifest = {'jobs':planned}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertEqual(memory_input(root,manifest,planned[0]),b'')
            with self.assertRaises(ValueError):
                memory_input(root,manifest,planned[1])
            for j in planned[:12]:
                p=root/'episodes'/j['id']/'runs'/'one'
                p.mkdir(parents=True)
                (p/'result.json').write_text(json.dumps({'success':j['id']=='t001'}))
                (p/'playbook_after.md').write_text('Memory from '+j['id'])
            self.assertEqual(memory_input(root,manifest,planned[1]),b'Memory from t001')
            for j in planned[12:]:
                expected=b'Memory from t012' if j['condition']=='memory' else b''
                self.assertEqual(memory_input(root,manifest,j),expected)
            # Multiple attempts cannot silently select a favorable result.
            extra=root/'episodes'/'t012'/'runs'/'retry'
            extra.mkdir()
            (extra/'result.json').write_text('{}')
            with self.assertRaises(ValueError):
                memory_input(root,manifest,next(j for j in planned[12:] if j['condition']=='memory'))


if __name__=='__main__':
    unittest.main()
