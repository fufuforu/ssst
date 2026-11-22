from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
import torch
from sprecon.sam_cache_parity import compare_cache_online,install_caches,same_masks


def row(mask):return dict(mask=mask.copy(),area=int(mask.sum()))
def masks():
 a=np.zeros((256,256),dtype=bool);a[20:180,30:200]=True
 b=np.zeros_like(a);b[190:220,180:230]=True
 return [row(a),row(b)]


def test_exact_permutation_without_changing_cache():
 a=masks();report=compare_cache_online(a,a[::-1]);assert report['accepted'] and report['mode']=='permutation_exact'
 assert not same_masks(a,a[::-1])


def test_one_pixel_cross_device_boundary():
 a=masks();b=masks();b[0]['mask'][20,30]=False;b[0]['area']-=1
 report=compare_cache_online(a,b);assert report['accepted'] and report['max_disagreement_pixels']==1
 assert report['mode']=='bounded_cross_device_difference'


def test_large_shift_count_change_and_tiny_structure_rejected():
 a=masks();b=masks();b[0]['mask']=np.roll(b[0]['mask'],10,axis=0)
 assert not compare_cache_online(a,b)['accepted']
 assert not compare_cache_online(a,a[:1])['accepted']
 x=np.zeros((256,256),bool);x[0,:10]=True;y=x.copy();y[0,0]=False
 assert not compare_cache_online([row(x)],[row(y)])['accepted']


def test_no_good_average_hides_a_bad_match():
 a=masks();b=masks();b[1]['mask']=np.roll(b[1]['mask'],2,axis=0)
 assert not compare_cache_online(a,b)['accepted']


def test_wrapper_keeps_original_cached_order_and_pixels(tmp_path):
 cached=masks();online=masks()[::-1]
 model=SimpleNamespace(sam_proposals=SimpleNamespace(forward=lambda rgb:[[online]]),_anchor_smoke=True,_anchor_diagnostic_config=dict(run_root=str(tmp_path)))
 counts=install_caches(model,tmp_path/'cache')
 with patch('sprecon.sam_cache_parity.read_masks',return_value=cached):result=model.sam_proposals.forward(torch.zeros(1,1,3,256,256))
 assert same_masks(result[0][0],cached)
 assert counts['sam_parity_verified']==1 and counts['sam_online_determinism_verified']==1
 assert list((tmp_path/'smoke').glob('SAM_PARITY_*.json'))


def test_within_device_nondeterminism_still_fails(tmp_path):
 a=masks();b=masks();b[0]['mask'][20,30]=False;b[0]['area']-=1
 sequence=iter([a,b]);model=SimpleNamespace(sam_proposals=SimpleNamespace(forward=lambda rgb:[[next(sequence)]]),_anchor_smoke=True)
 install_caches(model,tmp_path)
 with patch('sprecon.sam_cache_parity.read_masks',return_value=a),pytest.raises(ValueError,match='online repeat'):
  model.sam_proposals.forward(torch.zeros(1,1,3,256,256))


def test_hash_pinned_cache_remains_authoritative_for_online_count_difference(tmp_path):
 import hashlib,json
 cached=masks();online=masks()[:1]
 from scripts.dual_stream_frozen_cache import rgb_key
 view=torch.zeros(3,256,256);key=rgb_key(view)
 manifest=tmp_path/'pins.json';manifest.write_text(json.dumps(dict(cache_root=str(tmp_path/'cache'),entries={key:'0'*64})))
 cfg=dict(run_root=str(tmp_path),sam_cache_manifest=str(manifest),sam_cache_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
 model=SimpleNamespace(sam_proposals=SimpleNamespace(forward=lambda rgb:[[online]]),_anchor_smoke=True,_anchor_diagnostic_config=cfg)
 counts=install_caches(model,tmp_path/'cache')
 with patch('sprecon.sam_cache_parity.read_masks',return_value=cached):result=model.sam_proposals.forward(view[None,None])
 assert same_masks(result[0][0],cached)
 assert counts['sam_cache_authoritative_verified']==1 and counts['sam_online_difference_audited']==1


def test_pinned_payload_hash_mismatch_is_fatal(tmp_path):
 from sprecon.sam_cache_parity import read_masks,PinnedCacheMismatch
 p=tmp_path/'bad.pt';p.write_bytes(b'changed')
 with pytest.raises(PinnedCacheMismatch):read_masks(p,256,256,expected_sha256='0'*64)
