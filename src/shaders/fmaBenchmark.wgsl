@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  if (idx >= arrayLength(&data)) {
    return;
  }

  var v0 = data[idx];
  var v1 = v0 + 0.1;
  var v2 = v0 + 0.2;
  var v3 = v0 + 0.3;

  for (var i: u32 = 0u; i < 20000u; i = i + 1u) {
    v0 = fma(v0, 1.0000001, 0.0000001);
    v1 = fma(v1, 1.0000001, 0.0000002);
    v2 = fma(v2, 1.0000001, 0.0000003);
    v3 = fma(v3, 1.0000001, 0.0000004);
  }

  data[idx] = v0 + v1 + v2 + v3;
}