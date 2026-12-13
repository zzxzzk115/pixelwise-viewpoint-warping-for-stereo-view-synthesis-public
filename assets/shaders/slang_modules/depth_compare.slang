// Relative depth comparison shared by the warp and the pull-push inpainting (supplementary
// Eq. 1). Two normalized depths d_i, d_j are compatible when
//   |d_i - d_j| <= t (1 - max(d_i, d_j)) + eps,  eps = 1e-6.
//
// Depth is normalized to [0, 1], 0 at the near plane and 1 at the far plane. For a far plane
// much farther than the surfaces compared, 1 - d is approximately proportional to 1 / view
// depth, so the tolerance t acts as a fraction of view distance (0.01 is about 1 %). An
// absolute tolerance on d would lose resolution towards the far plane. eps keeps the test
// defined at d = 1.
module depth_compare;

public static const float kDepthViewFloor = 1e-6;

// True when farZ lies behind nearZ by more than the tolerance. farZ is the larger depth.
public bool depthViewSeparated(float nearZ, float farZ, float relTolerance)
{
    return (farZ - nearZ) > relTolerance * (1.0 - farZ) + kDepthViewFloor;
}

// Eq. (1): true when the two depths are compatible. The argument order does not matter.
public bool depthViewSameSurface(float a, float b, float relTolerance)
{
    return !depthViewSeparated(min(a, b), max(a, b), relTolerance);
}
