import fmaShaderCode from '../shaders/fmaBenchmark.wgsl?raw';

export interface FmaBenchmarkResult {
  medianTimeMs: number;
  minTimeMs: number;
  maxTimeMs: number;
  gflops: number;
  elements: number;
  runs: number;
  timingMethod: 'gpu-timestamp' | 'cpu-wall-clock';
}

export async function runFmaBenchmark(): Promise<FmaBenchmarkResult> {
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

  const elements = 2_097_152;
  const workgroupSize = 256;
  const workgroupCount = Math.ceil(elements / workgroupSize);
  const iterationsPerThread = 20_000;
  const fmasPerIteration = 4;
  const warmupRuns = 5;
  const measuredRuns = 15;

  const input = new Float32Array(elements);
  for (let i = 0; i < elements; i++) {
    input[i] = (i % 100) * 0.01;
  }

  const gpuBuffer = device.createBuffer({
    size: input.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });

  device.queue.writeBuffer(gpuBuffer, 0, input);

  const shaderModule = device.createShaderModule({ code: fmaShaderCode });

  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: {
      module: shaderModule,
      entryPoint: 'main',
    },
  });

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: gpuBuffer } }],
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
    passEncoder.dispatchWorkgroups(workgroupCount);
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

  gpuBuffer.destroy();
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

  const flopsPerRun = elements * iterationsPerThread * fmasPerIteration * 2;
  const gflops = flopsPerRun / (medianTimeMs / 1000) / 1e9;

  return {
    medianTimeMs,
    minTimeMs,
    maxTimeMs,
    gflops,
    elements,
    runs: measuredRuns,
    timingMethod: supportsTimestamp ? 'gpu-timestamp' : 'cpu-wall-clock',
  };
}