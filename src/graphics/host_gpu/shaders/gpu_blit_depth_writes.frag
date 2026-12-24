#version 450 core
#extension GL_EXT_samplerless_texture_functions : require

layout(binding = 0, set = 0) uniform texture2D writes;

void main() {
	float depth = texelFetch(writes, ivec2(gl_FragCoord.xy), 0).r;
	if (depth < 0.0) discard; // Still what BlitHelper::BeginDepthWrites cleared it to.
	gl_FragDepth = depth;
}
