#version 450

// The walk of gpu_test_queue_walk.comp for each pixel.
layout(location = 0) out vec4 color;

layout(set = 0, binding = 0, std430) readonly buffer Words { uint words[]; };
layout(push_constant) uniform Push { uint steps; };

void main() {
	uint at = uint(gl_FragCoord.x) * 97u + uint(gl_FragCoord.y) * 193u;
	for (uint i = 0u; i < steps; ++i) at = at * 61u + 17u + words[at & 0xffffu];
	color = unpackUnorm4x8(at);
}
