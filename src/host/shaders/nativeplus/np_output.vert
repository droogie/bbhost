// SPDX-FileCopyrightText: Copyright 2026 LRF17 (Native+ HDR)
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native+'s presenting pass (np_output.frag): one triangle over the whole viewport, the swapchain
// image; the fragment shader places the picture itself.

#version 450

void main() {
    vec2 t = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    gl_Position = vec4(t * 2.0 - 1.0, 0.0, 1.0);
}
