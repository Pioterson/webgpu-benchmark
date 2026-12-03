struct Uniforms {
  size: u32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> matrixA: array<f32>;
@group(0) @binding(2) var<storage, read> matrixB: array<f32>;
@group(0) @binding(3) var<storage, read_write> matrixC: array<f32>;

const TILE_SIZE: u32 = 16u;

var<workgroup> tileA: array<array<f32, 16>, 16>;
var<workgroup> tileB: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let N = uniforms.size;
  let row = global_id.y;
  let col = global_id.x;

  var sum: f32 = 0.0;
  let numTiles = N / TILE_SIZE;

  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    let tiledCol = t * TILE_SIZE + local_id.x;
    let tiledRow = t * TILE_SIZE + local_id.y;

    tileA[local_id.y][local_id.x] = matrixA[row * N + tiledCol];
    tileB[local_id.y][local_id.x] = matrixB[tiledRow * N + col];

    workgroupBarrier();

    for (var k: u32 = 0u; k < TILE_SIZE; k = k + 1u) {
      sum = fma(tileA[local_id.y][k], tileB[k][local_id.x], sum);
    }

    workgroupBarrier();
  }

  matrixC[row * N + col] = sum;
}