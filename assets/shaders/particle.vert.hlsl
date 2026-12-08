// Analytic particles (render/particles.py): each instance is a spawn record, and its state at
// `now` is a closed-form function of it, so the CPU never touches a particle after spawning it.
// Drawn as cubes (the built-in cube mesh) and shaded by lit.frag like every voxel.
//
//   position  p0 + v0 (1 - e^(-k t)) / k + a t^2 / 2       (t: seconds since birth, k: drag)
//   velocity  v0 e^(-k t) + a t
//   size      size (1 - f^2), f = age / life: full for most of its life, then gone
//   glow      emission (1 - f)^2: sparks and embers cool down
// Sparks (stretch > 0) point along their velocity, lengthened with speed; everything else tumbles
// about an axis picked by its seed. Outside its life a particle collapses to a point (no pixels).

cbuffer Frame : register(b0, space1)
{
    row_major float4x4 view_proj;  // clip = mul(view_proj, world)
};

cbuffer Particles : register(b1, space1)
{
    float4 clock;  // x: now (ticks of the particle pool, fractional)
};

struct VSInput
{
    [[vk::location(0)]] float3 position : TEXCOORD0;
    [[vk::location(1)]] float3 normal : TEXCOORD1;
    [[vk::location(2)]] float4 color_ao : TEXCOORD2;
    [[vk::location(3)]] float2 emission : TEXCOORD3;
    [[vk::location(4)]] float4 pos_size : TEXCOORD4;      // spawn position, size
    [[vk::location(5)]] float4 vel_drag : TEXCOORD5;      // spawn velocity, drag (1/s)
    [[vk::location(6)]] float4 accel_spin : TEXCOORD6;    // acceleration, tumble (rad/s)
    [[vk::location(7)]] float4 life_info : TEXCOORD7;     // birth, life (ticks), stretch, glow
    [[vk::location(8)]] float4 color_seed : TEXCOORD8;    // linear rgb, random 0..1
};

struct VSOutput
{
    float4 position : SV_Position;
    [[vk::location(0)]] float3 world_pos : TEXCOORD0;
    [[vk::location(1)]] float3 normal : TEXCOORD1;
    [[vk::location(2)]] float4 albedo_ao : TEXCOORD2;
    [[vk::location(3)]] float2 emission_flash : TEXCOORD3;
};

static const float TICK_SECONDS = 1.0 / 60.0;

// Rotate v by angle about the unit axis (Rodrigues).
float3 rotate(float3 v, float3 axis, float c, float s)
{
    return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

VSOutput main(VSInput input)
{
    float age = max(clock.x - input.life_info.x, 0.0);
    float life = input.life_info.y;
    float f = age / max(life, 1e-3);
    float t = age * TICK_SECONDS;

    float drag = input.vel_drag.w;
    float decay = exp(-drag * t);
    float travel = drag > 1e-4 ? (1.0 - decay) / drag : t;
    float3 accel = input.accel_spin.xyz;
    float3 centre = input.pos_size.xyz + input.vel_drag.xyz * travel + 0.5 * accel * t * t;
    float3 velocity = input.vel_drag.xyz * decay + accel * t;
    float size = age < life ? input.pos_size.w * (1.0 - f * f) : 0.0;

    float3 offset;
    float3 normal;
    float stretch = input.life_info.z;
    if (stretch > 0.0)
    {
        float speed = length(velocity);
        float3 forward = speed > 1e-4 ? velocity / speed : float3(0.0, 1.0, 0.0);
        float3 side = cross(forward, float3(0.0, 0.0, 1.0));
        side = dot(side, side) > 1e-6 ? normalize(side) : float3(1.0, 0.0, 0.0);
        float3 up = cross(side, forward);
        float3 p = input.position * size;
        offset = side * p.x + forward * (p.y * (1.0 + stretch * speed)) + up * p.z;
        normal = side * input.normal.x + forward * input.normal.y + up * input.normal.z;
    }
    else
    {
        float seed = input.color_seed.w;
        float3 axis = frac(sin(seed * float3(12.9898, 78.233, 37.719)) * 43758.5453) - 0.5;
        axis = normalize(axis + float3(1e-3, 0.0, 0.0));
        float angle = input.accel_spin.w * t + seed * 6.2831853;
        float c = cos(angle);
        float s = sin(angle);
        offset = rotate(input.position * size, axis, c, s);
        normal = rotate(input.normal, axis, c, s);
    }

    float3 world = centre + offset;
    float glow = input.life_info.w * (1.0 - f) * (1.0 - f);

    VSOutput output;
    output.position = mul(view_proj, float4(world, 1.0));
    output.world_pos = world;
    output.normal = normal;
    output.albedo_ao = float4(input.color_ao.rgb * input.color_seed.rgb, input.color_ao.a);
    output.emission_flash = float2(input.emission.x + glow, 0.0);
    return output;
}
