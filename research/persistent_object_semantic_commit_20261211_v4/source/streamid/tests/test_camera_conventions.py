import torch
from streamid.vendor.streamvggt.utils.pose_enc import extri_intri_to_pose_encoding,pose_encoding_to_extri_intri


def test_official_pose_xyzw_opencv_and_renderer_transpose():
    extrinsics=torch.tensor([[[[0.,-1.,0.,1.],[1.,0.,0.,2.],[0.,0.,1.,3.]]]])
    k=torch.tensor([[[[400.,0.,259.],[0.,420.,259.],[0.,0.,1.]]]])
    encoded=extri_intri_to_pose_encoding(extrinsics,k,(518,518))
    # A 90-degree rotation around z uses scalar-last [0,0,sin45,cos45].
    expected=torch.tensor([0.,0.,2**-.5,2**-.5])
    torch.testing.assert_close(encoded[0,0,3:7],expected,atol=1e-6,rtol=1e-6)
    decoded,intrinsics=pose_encoding_to_extri_intri(encoded,(518,518))
    torch.testing.assert_close(decoded,extrinsics,atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(intrinsics,k,atol=1e-4,rtol=1e-6)
    w2c=torch.eye(4)[None,None];w2c[:,:,:3]=decoded
    c2w=torch.linalg.inv(w2c)
    renderer_view=torch.linalg.inv(c2w).transpose(-1,-2)
    torch.testing.assert_close(renderer_view,w2c.transpose(-1,-2))
