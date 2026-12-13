// Environment (sky) radiance as a function of the world-space ray direction.
//
// The environment is at infinite distance and has no parallax between the two eyes. Sky pixels
// are written at depth 1, which the warp and the inpainting treat as a separate class.
//
// Two sources share the interface: an analytic gradient sky with a sun disc, and an
// equirectangular HDR map. Radiance is linear and unbounded.
module environment;

import lights;
import camera;

// World-space direction of the view ray through a texture coordinate, from the unprojected
// far-plane point.
public float3 environmentRayDirection(Camera camera, float2 uv)
{
    const float3 viewDir = viewPositionFromDepth(1.0, uv, camera.inversedProjection);
    return normalize(mul(camera.inversedView, float4(viewDir, 0.0)).xyz);
}

// skyParams.x: 0 off, 1 analytic sky, 2 equirectangular map.
public bool environmentEnabled(LightBlock lights) { return lights.skyParams.x > 0.5; }

// Radiance from the equirectangular map. Texture and sampler are parameters, so the module
// declares no bindings. Level 0 is sampled explicitly: screen-space derivatives of the
// latitude/longitude coordinate are discontinuous at the u seam.
public float3 evalEnvironmentMap(LightBlock lights, Texture2D map, SamplerState samp, float3 dir)
{
    const float2 uv = environmentEquirectUv(dir, lights.skyHorizon.a);
    return map.SampleLevel(samp, uv, 0.0).rgb * lights.skyParams.y;
}

// Latitude/longitude texture coordinate of a direction. u is measured from the -Z axis, so that
// -Z maps to the center of the map. yawTurns rotates the map about the vertical axis, in turns;
// evalEnvironmentMap passes skyHorizon.a.
public float2 environmentEquirectUv(float3 dir, float yawTurns)
{
    const float phi   = atan2(dir.x, -dir.z) + yawTurns * 6.28318530718;
    const float theta = acos(clamp(dir.y, -1.0, 1.0));
    return float2(phi * 0.15915494309 + 0.5, theta * 0.31830988618);
}

// Analytic sky: a zenith/horizon/ground gradient with a sun disc and a halo around it. The
// gradient does not depend on the sun direction.
public float3 evalEnvironment(LightBlock lights, float3 dir)
{
    if (!environmentEnabled(lights))
        return float3(0.0);

    const float h = clamp(dir.y, -1.0, 1.0);
    float3 color;
    if (h >= 0.0)
    {
        // The square root concentrates the gradient near the horizon.
        color = lerp(lights.skyHorizon.rgb, lights.skyZenith.rgb, sqrt(h));
    }
    else
    {
        color = lerp(lights.skyHorizon.rgb, lights.skyGround.rgb, saturate(-h * 4.0));
    }

    // The sun lies opposite to the direction in which the directional light travels.
    const float3 toSun = normalize(-lights.directionalLight.direction);
    const float  mu    = dot(dir, toSun);
    const float  cosR  = lights.skyParams.z;

    // Halo, then the disc where the direction is within the sun's angular radius.
    color += lights.directionalLight.color * pow(saturate(mu), 64.0) * 0.35;
    if (mu >= cosR)
        color += lights.directionalLight.color * lights.skyParams.w;

    return color * lights.skyParams.y;
}
