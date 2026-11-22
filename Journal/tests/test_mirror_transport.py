import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from mirror_transport import download_checkpoint, validate_encoder


class MirrorTransportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.body = b'complete-checkpoint-fixture'
        self.record = dict(repo_id='timm/fixture', revision='a' * 40, filename='model.safetensors',
                           size=len(self.body), sha256=hashlib.sha256(self.body).hexdigest(),
                           metadata_source='https://huggingface.co/api/models/timm/fixture?blobs=true')

    def test_truncated_download_retried_before_accepting_file(self):
        with patch('mirror_transport.urllib.request.urlopen', side_effect=[io.BytesIO(self.body[:3]), io.BytesIO(self.body)]):
            path, record = download_checkpoint(self.record, self.tmp.name)
        self.assertEqual(path.read_bytes(), self.body)
        self.assertEqual(record['attempts'], 2)
        self.assertEqual(list(Path(self.tmp.name).glob('*.partial')), [])

    def test_wrong_content_with_correct_size_never_accepted(self):
        with patch('mirror_transport.urllib.request.urlopen', return_value=io.BytesIO(b'x' * len(self.body))):
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                download_checkpoint(self.record, self.tmp.name, attempts=1)
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])

    def test_mutable_revision_rejected_without_network(self):
        with patch('mirror_transport.urllib.request.urlopen') as network:
            with self.assertRaisesRegex(ValueError, 'immutable'):
                download_checkpoint(dict(self.record, revision='main'), self.tmp.name)
        network.assert_not_called()

    def test_slow_but_progressing_transfer_keeps_hash_validation(self):
        body=b'a'*(32*1024*1024)
        record=dict(self.record,size=len(body),sha256=hashlib.sha256(body).hexdigest())
        ticks=iter(range(0,2000,25))
        with patch('mirror_transport.urllib.request.urlopen',return_value=io.BytesIO(body)), patch('mirror_transport.time.monotonic',side_effect=lambda:next(ticks)):
            path,transport=download_checkpoint(record,self.tmp.name,attempts=1)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),record['sha256'])
        self.assertEqual(transport['attempts'],1)

    def test_encoder_or_transform_change_rejected(self):
        expected = dict(encoder_state_sha256='existing', transform='original transform')
        with self.assertRaisesRegex(ValueError, 'encoder tensors'):
            validate_encoder(expected, 'different', expected['transform'])
        with self.assertRaisesRegex(ValueError, 'preprocessing'):
            validate_encoder(expected, expected['encoder_state_sha256'], 'different')
        self.assertEqual(validate_encoder(expected, 'existing', 'original transform'),
                         'exact_prior_encoder_hash_and_transform_match')


if __name__ == '__main__':
    unittest.main()
