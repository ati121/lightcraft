// One invocation per input pixel and four output channels. The first plane is
// normalized Y. All eight stages operate at the original resolution.
@compute @workgroup_size(8, 8, 1)
fn fsrcnn_conv(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = pu(0u);
    let h = pu(1u);
    if id.x >= w || id.y >= h { return; }
    let inputs = pu(2u);
    let blocks = pu(3u);
    let size = pu(4u);
    let offset = pu(5u) + id.z;
    var total = coeff[offset];
    let slope = coeff[offset + blocks];
    var index = offset + 2u * blocks;
    for (var ky = 0u; ky < size; ky++) {
        let y = min(h - 1u, max(id.y + ky, size / 2u) - size / 2u);
        for (var kx = 0u; kx < size; kx++) {
            let x = min(w - 1u, max(id.x + kx, size / 2u) - size / 2u);
            let start = (y * w + x) * inputs;
            for (var i = 0u; i < inputs; i++) {
                total += src[start + i] * coeff[index];
                index += blocks;
            }
        }
    }
    dst[(id.y * w + id.x) * blocks + id.z] = select(total * slope, total, total >= vec4<f32>(0.0));
}
