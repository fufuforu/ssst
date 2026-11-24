"""Physical units, finite-child dispersion, covariance and attribution invariants."""
import unittest
import numpy as np
from stagea_gain.metrics import unproject,normals,covariance,geometry,utilization,region_rows
class GainMetrics(unittest.TestCase):
 def test_pixel_centers_and_fixed_metric_camera_conversion(self):
  depth=np.ones((1,3,3));pose=np.eye(4)[None];pose[0,0,3]=.15
  p=unproject(depth,pose,np.array([[1.,1.,.5,.5]]));np.testing.assert_allclose(p[0,0,0],[1,0,1])
  n=normals(p,depth);np.testing.assert_allclose(n[0,1,1],[0,0,1]);depth[:]=0
  self.assertTrue(np.isnan(normals(p,depth)).all())
 def test_covariance_has_true_scale_and_quaternion_convention(self):
  g=np.zeros((2,23));g[:,4:7]=[1,2,3];g[0,7]=1;g[1,7]=np.sqrt(.5);g[1,10]=np.sqrt(.5)
  cov=covariance(g);np.testing.assert_allclose(cov[0],np.diag([1,4,9]));np.testing.assert_allclose(cov[1],np.diag([4,1,9]),atol=1e-12)
 def test_observed_surface_distance_and_utilization_scaling(self):
  g=np.zeros((8,23));g[:,0]=np.tile([-.03,-.01,.01,.03],2);g[4:,2]=.2;g[:,4:7]=.01;g[:,7]=1
  gt=g[:4,:3].copy();normal=np.tile([0.,0,1],(4,1));a=np.array([[0.,0,0],[0.,0,.2]])
  s,t,aux=geometry(g,a,np.ones(2),gt,normal,4,subsample_repeats=1)
  self.assertAlmostEqual(s['gs_to_surface_m_mean'],.1);self.assertAlmostEqual(s['gs_to_tangent_plane_m_mean'],.1)
  self.assertAlmostEqual(t[0]['dispersion_unbiased_m'],np.sqrt(.002/3))
  w=np.r_[np.ones(4),np.zeros(4)];x=utilization(w,4,aux);y=utilization(w*100,4,aux)
  self.assertEqual(x['gs_ess'],4);self.assertEqual(x['contribution_weighted_surface_distance_m'],0)
  empty=utilization(w*0,4,aux);self.assertIsNone(empty['contribution_weighted_surface_distance_m']);self.assertEqual(empty['gs_entropy_effective'],0)
  self.assertAlmostEqual(x['gs_ess_fraction'],y['gs_ess_fraction']);self.assertAlmostEqual(x['token_ess_fraction_mass_weighted'],1.)
 def test_common_tiles_separate_rgb_and_raw_depth_gain(self):
  rgb=np.ones((4,4,3))*.3;d=np.ones((4,4));pred={'A0':(rgb+.1,d+.2),'A1':(rgb,d+.1),'A2':(rgb+.05,d)}
  rows=region_rows(rgb,d,pred,'same_window','room',2,tile=2)
  self.assertEqual(len(rows),4)
  for r in rows:self.assertAlmostEqual(r['A1_rgb_gain'],.01);self.assertAlmostEqual(r['A2_depth_gain'],.2)
if __name__=='__main__':unittest.main()
