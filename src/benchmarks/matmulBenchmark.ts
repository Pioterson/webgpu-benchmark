import matmulShaderCode from '../shaders/matmulBenchmark.wgsl?raw';

export interface MatmulBenchmarkResult {
  medianTimeMs: number;
  minTimeMs: number;
  maxTimeMs: number;
  gflops: number;
  matrixSize: number;
  runs: number;
  timingMethod: 'gpu-timestamp' | 'cpu-wall-clock';
}

export async function runMatmulBenchmark(): Promise<MatmulBenchmarkResult> {
  if (!navigator.gpu) {
    throw new Error('WebGPU nie jest wspierane w tej przeglądarce.');
  }

  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });

  if (!adapter) {
    throw new Error('Nie znaleziono adaptera GPU.');
  }

  const supportsTimestamp = adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({
    requiredFeatures: supportsTimestamp ? ['timestamp-query'] : [],
  });

  const matrixSize = 2048;
  const tileSize = 16;
  const workgroupCount = matrixSize / tileSize;
  const elementCount = matrixSize * matrixSize;
  const byteSize = elementCount * 4;
  const warmupRuns = 3;
  const measuredRuns = 10;

  const dataA = new Float32Array(elementCount);
  const dataB = new Float32Array(elementCount);
  for (let i = 0; i < elementCount; i++) {
    dataA[i] = (i % 100) * 0.01;
    dataB[i] = ((i + 17) % 100) * 0.01;
  }

  const uniformBuffer = device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(uniformBuffer, 0, new Uint32Array([matrixSize]));

  const bufferA = device.createBuffer({
    size: byteSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(bufferA, 0, dataA);

  const bufferB = device.createBuffer({
    size: byteSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(bufferB, 0, dataB);

  const bufferC = device.createBuffer({
    size: byteSize,
    usage: GPUBufferUsage.STORAGE,
  });

  const shaderModule = device.createShaderModule({ code: matmulShaderCode });

  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: {
      module: shaderModule,
      entryPoint: 'main',
    },
  });

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: bufferA } },
      { binding: 2, resource: { buffer: bufferB } },
      { binding: 3, resource: { buffer: bufferC } },
    ],
  });

  let querySet: GPUQuerySet | null = null;
  let resolveBuffer: GPUBuffer | null = null;
  let resultBuffer: GPUBuffer | null = null;

  if (supportsTimestamp) {
    querySet = device.createQuerySet({
      type: 'timestamp',
      count: 2,
    });
    resolveBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    resultBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }

  const executeRun = async (measure: boolean): Promise<number> => {
    const commandEncoder = device.createCommandEncoder();

    const passDescriptor: GPUComputePassDescriptor =
      measure && supportsTimestamp && querySet
        ? {
            timestampWrites: {
              querySet,
              beginningOfPassWriteIndex: 0,
              endOfPassWriteIndex: 1,
            },
          }
        : {};

    const passEncoder = commandEncoder.beginComputePass(passDescriptor);
    passEncoder.setPipeline(pipeline);
    passEncoder.setBindGroup(0, bindGroup);
    passEncoder.dispatchWorkgroups(workgroupCount, workgroupCount);
    passEncoder.end();

    if (measure && supportsTimestamp && querySet && resolveBuffer && resultBuffer) {
      commandEncoder.resolveQuerySet(querySet, 0, 2, resolveBuffer, 0);
      commandEncoder.copyBufferToBuffer(resolveBuffer, 0, resultBuffer, 0, 16);
      device.queue.submit([commandEncoder.finish()]);

      await resultBuffer.mapAsync(GPUMapMode.READ);
      const timestamps = new BigInt64Array(resultBuffer.getMappedRange().slice(0));
      resultBuffer.unmap();

      const elapsedNs = Number(timestamps[1] - timestamps[0]);
      return elapsedNs / 1e6;
    }

    const start = performance.now();
    device.queue.submit([commandEncoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    const end = performance.now();
    return end - start;
  };

  for (let w = 0; w < warmupRuns; w++) {
    await executeRun(false);
  }

  const runTimes: number[] = [];
  for (let r = 0; r < measuredRuns; r++) {
    const elapsedMs = await executeRun(true);
    runTimes.push(elapsedMs);
  }

  uniformBuffer.destroy();
  bufferA.destroy();
  bufferB.destroy();
  bufferC.destroy();
  querySet?.destroy();
  resolveBuffer?.destroy();
  resultBuffer?.destroy();

  runTimes.sort((a, b) => a - b);
  const mid = Math.floor(runTimes.length / 2);
  const medianTimeMs =
    runTimes.length % 2 !== 0
      ? runTimes[mid]
      : (runTimes[mid - 1] + runTimes[mid]) / 2;

  const minTimeMs = runTimes[0];
  const maxTimeMs = runTimes[runTimes.length - 1];

  const flopsPerRun = 2 * matrixSize * matrixSize * matrixSize;
  const gflops = flopsPerRun / (medianTimeMs / 1000) / 1e9;

  return {
    medianTimeMs,
    minTimeMs,
    maxTimeMs,
    gflops,
    matrixSize,
    runs: measuredRuns,
    timingMethod: supportsTimestamp ? 'gpu-timestamp' : 'cpu-wall-clock',
  };
}