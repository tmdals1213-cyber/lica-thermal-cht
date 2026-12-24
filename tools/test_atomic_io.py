import errno,importlib.util,io,json,tempfile,unittest
from pathlib import Path
from contextlib import redirect_stderr
from unittest.mock import patch
from lica_thermal.atomic_io import atomic_json

class AtomicTests(unittest.TestCase):
 def test_transient_sharing_violation_retries_without_exposing_partial_json(self):
  with tempfile.TemporaryDirectory() as folder:
   target=Path(folder)/'status.json';target.write_text('{"old":1}')
   import lica_thermal.atomic_io as module
   replace=module.os.replace;attempts=[0]
   def locked(source,dest):
    attempts[0]+=1
    if attempts[0]<4:
     self.assertEqual(json.loads(target.read_text()),{'old':1})
     raise PermissionError('simulated reader sharing lock')
    return replace(source,dest)
   with patch.object(module.os,'replace',side_effect=locked):count=atomic_json(target,{'new':2},delay_s=.0001)
   self.assertEqual(count,3);self.assertEqual(json.loads(target.read_text()),{'new':2});self.assertFalse(list(Path(folder).glob('*.tmp')))
 def test_permanent_permission_error_is_bounded_and_preserves_previous_file(self):
  with tempfile.TemporaryDirectory() as folder:
   target=Path(folder)/'status.json';target.write_text('{"old":1}')
   with patch('lica_thermal.atomic_io.os.replace',side_effect=PermissionError('locked')):
    with self.assertRaises(PermissionError):atomic_json(target,{'new':2},timeout_s=.001,delay_s=.0001)
   self.assertEqual(json.loads(target.read_text()),{'old':1});self.assertFalse(list(Path(folder).glob('*.tmp')))
 def test_disk_full_error_and_nonfinite_data_are_not_hidden(self):
  with tempfile.TemporaryDirectory() as folder:
   target=Path(folder)/'status.json';target.write_text('{"old":1}')
   with patch('lica_thermal.atomic_io.os.replace',side_effect=OSError(errno.ENOSPC,'disk full')):
    with self.assertRaises(OSError):atomic_json(target,{'new':2})
   with self.assertRaises(ValueError):atomic_json(target,{'bad':float('nan')})
   self.assertEqual(json.loads(target.read_text()),{'old':1})
 def test_only_optional_monitor_status_failure_is_nonfatal(self):
  p=Path(__file__).resolve().parents[1]/'examples/brake_disc/src/common.py'
  spec=importlib.util.spec_from_file_location('brake_common_io_test',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  with patch.object(module,'atomic_json',side_effect=PermissionError('locked')),redirect_stderr(io.StringIO()) as stream:
   state={};self.assertIsNone(module.write('status.json',state));self.assertEqual(state['status_io_warnings'],1)
   self.assertIn('monitor_write_warning',stream.getvalue())
   with self.assertRaises(PermissionError):module.write('geometry_audit.json',{})

if __name__=='__main__':unittest.main()
