"""The Clean layout as a test: within one simulator the four base paradigms share their prompt sections, motion
executor, observation formatting and default hyper-parameters, and a memory variant differs from its base only in
the memory mechanism. Source text is compared, so no simulator or model is needed."""
import dataclasses
import importlib
import inspect
import os
import re
import unittest

os.environ.setdefault('CLEANRUA_MODEL_NAME', 'test')
os.environ.setdefault('CLEANRUA_BASE_URL', 'http://localhost')
os.environ.setdefault('CLEANRUA_API_KEY', 'test')

PARADIGMS = ('direct', 'cap', 'delegate', 'monitor')
SIMULATORS = {'robodojo': 'RoboDojoWrapper', 'dexjoco': 'DexJoCoWrapper'}
# Executor and formatting methods that must be identical wherever they exist; CaP's `_move` returns a dict instead.
SHARED_METHODS = ('_with_poses', '_hold', 'move', 'hold', 'capture_scene', 'finish', 'parse_action', 'schemas', 'step')
# Fields whose defaults are allowed to differ between paradigms, because they only exist for some of them.
PARADIGM_FIELDS = {'exp_name'}


def load(name):
    return importlib.import_module(f'cleanrua.{name}')


def sections(prompt: str) -> dict:
    """Prompt sections keyed by their `# Header` line."""
    parts = re.split(r'^(?=# )', prompt, flags=re.M)
    return {part.split('\n', 1)[0]: part for part in parts[1:]}


def source(cls, method):
    return inspect.getsource(getattr(cls, method)) if hasattr(cls, method) else None


class SharedSectionsTest(unittest.TestCase):
    def test_base_paradigms_share_prompt_sections_executor_and_defaults(self):
        for simulator, wrapper in SIMULATORS.items():
            modules = {p: load(f'{p}_{simulator}') for p in PARADIGMS}
            prompts = {p: sections(m.RUAgent.system_prompt) for p, m in modules.items()}
            for header in set.intersection(*(set(s) for s in prompts.values())):
                texts = {p: s[header] for p, s in prompts.items()}
                self.assertEqual(len(set(texts.values())), 1, f'{simulator}: section {header!r} differs: {texts}')
            for method in SHARED_METHODS:
                texts = {p: source(getattr(m, wrapper), method) for p, m in modules.items()}
                texts = {p: t for p, t in texts.items() if t is not None}
                self.assertEqual(len(set(texts.values())), 1, f'{simulator}: {wrapper}.{method} differs between {list(texts)}')
            defaults = {p: {f.name: f.default for f in dataclasses.fields(m.Args)} for p, m in modules.items()}
            for field in set.intersection(*(set(d) for d in defaults.values())) - PARADIGM_FIELDS:
                values = {p: d[field] for p, d in defaults.items()}
                self.assertEqual(len(set(map(repr, values.values()))), 1, f'{simulator}: Args.{field} differs: {values}')

    def test_memory_variants_change_only_the_memory_mechanism(self):
        for simulator, wrapper in SIMULATORS.items():
            for paradigm in ('direct', 'cap'):  # Delegate/Monitor memory lives in cleanrua/experimental/.
                base, memory = load(f'{paradigm}_{simulator}'), load(f'{paradigm}_memory_{simulator}')
                self.assertEqual(inspect.getsource(getattr(base, wrapper)), inspect.getsource(getattr(memory, wrapper)),
                                 f'{paradigm}_memory_{simulator}: wrapper differs from its base')
                self.assertEqual(base.RUAgent.system_prompt, memory.RUAgent.system_prompt,
                                 f'{paradigm}_memory_{simulator}: system prompt differs from its base')
                self.assertEqual(inspect.getsource(base.RUAgent.get_action), inspect.getsource(memory.RUAgent.get_action),
                                 f'{paradigm}_memory_{simulator}: get_action differs from its base')
                base_fields = {f.name: f.default for f in dataclasses.fields(base.Args)}
                memory_fields = {f.name: f.default for f in dataclasses.fields(memory.Args)}
                for field, default in base_fields.items():
                    if field != 'exp_name':
                        self.assertEqual(repr(default), repr(memory_fields[field]),
                                         f'{paradigm}_memory_{simulator}: Args.{field} differs from its base')
                self.assertEqual(set(memory_fields) - set(base_fields),
                                 {'memory_dir', 'learn', 'playbook_chars', 'reflection_max_tokens'})

    def test_method_variants_add_their_mechanism_and_nothing_else(self):
        """depth and solve extend Direct, rax extends CaP: the base's prompt sections, Args defaults and unchanged
        methods stay identical, so a comparison with the base isolates one method."""
        variants = {  # (variant, base): the base prompt sections a variant may reword, the base methods it replaces,
            ('direct_depth', 'direct'): ({'# Acting with tools'}, {'reset'}, {'depth_images', 'depth_queries'}),
            ('direct_solve', 'direct'): ({'# Acting with tools'}, {'move', 'reset'}, {'max_point_queries'}),
            ('cap_rax', 'cap'): (set(), {'step', 'run_code', 'reset'},
                                 {'memory_dir', 'learn', 'attempts', 'verify_runs', 'compile_max_tokens'}),
        }  # and the Args it adds.
        strip = lambda text: re.sub(r'"""[\s\S]*?"""', '', text, count=1)  # Tool docstrings may name the new tools.
        for simulator, wrapper in SIMULATORS.items():
            for (variant, paradigm), (reworded, replaced, added) in variants.items():
                base, module = load(f'{paradigm}_{simulator}'), load(f'{variant}_{simulator}')
                name = f'{variant}_{simulator}'
                base_prompt, prompt = sections(base.RUAgent.system_prompt), sections(module.RUAgent.system_prompt)
                for header, text in base_prompt.items():
                    self.assertIn(header, prompt, f'{name}: prompt section {header!r} dropped')
                    if header not in reworded:
                        self.assertEqual(text, prompt[header], f'{name}: prompt section {header!r} differs')
                base_wrapper, module_wrapper = getattr(base, wrapper), getattr(module, wrapper)
                for method in set(SHARED_METHODS + ('_move', 'run_code', '_state', 'reset')) - replaced:
                    if hasattr(base_wrapper, method) and hasattr(module_wrapper, method):
                        self.assertEqual(strip(source(base_wrapper, method)), strip(source(module_wrapper, method)),
                                         f'{name}: {wrapper}.{method} differs from its base')
                base_fields = {f.name: f.default for f in dataclasses.fields(base.Args)}
                fields = {f.name: f.default for f in dataclasses.fields(module.Args)}
                for field, default in base_fields.items():
                    if field != 'exp_name':
                        self.assertEqual(repr(default), repr(fields[field]), f'{name}: Args.{field} differs from its base')
                self.assertEqual(set(fields) - set(base_fields), added, f'{name}: unexpected Args')


if __name__ == '__main__':
    unittest.main()
