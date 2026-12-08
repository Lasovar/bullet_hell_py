// Bitmap text: one instanced quad (6 vertices from SV_VertexID) per glyph, positioned in pixels.

cbuffer Screen : register(b0, space1)
{
    float4 screen;  // xy: output size in pixels
};

struct VSInput
{
    [[vk::location(0)]] float4 pos_size_glyph : TEXCOORD0;  // x, y (top-left, px), size (px), glyph
    [[vk::location(1)]] float4 color : TEXCOORD1;           // premultiplied in the fragment shader
};

struct VSOutput
{
    float4 position : SV_Position;
    [[vk::location(0)]] float2 uv : TEXCOORD0;
    [[vk::location(1)]] float4 color : TEXCOORD1;
};

static const float2 CORNERS[6] = {
    float2(0, 0), float2(1, 0), float2(1, 1), float2(0, 0), float2(1, 1), float2(0, 1)
};

VSOutput main(VSInput input, uint vertex_id : SV_VertexID)
{
    float2 corner = CORNERS[vertex_id % 6];
    float2 px = input.pos_size_glyph.xy + corner * input.pos_size_glyph.z;
    float glyph = input.pos_size_glyph.w;
    float2 cell = float2(fmod(glyph, 16.0), floor(glyph / 16.0));

    VSOutput output;
    output.position = float4(px.x / screen.x * 2.0 - 1.0, 1.0 - px.y / screen.y * 2.0, 0.0, 1.0);
    output.uv = (cell + corner) / float2(16.0, 8.0);
    output.color = input.color;
    return output;
}
