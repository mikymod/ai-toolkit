import { NextResponse } from 'next/server';
import { exec, execSync } from 'child_process';
import { promisify } from 'util';
import { createRequire } from 'module';
import os from 'os';

const execAsync = promisify(exec);

interface MacGpuResult {
  name: string;
  memUsed: number;
  memTotal: number;
  gpuLoad: number;
  temperature: number;
  fanSpeed: number;
  powerDraw: number;
}

async function getMacGpuInfo(): Promise<MacGpuResult | null> {
  try {
    const memoryTotal = os.totalmem() / (1024 * 1024);

    // Get GPU name and core count from system_profiler
    let gpuName = 'Apple GPU';
    try {
      const spOut = execSync(
        'system_profiler SPDisplaysDataType 2>/dev/null | grep -E "Chipset Model|Total Number of Cores"',
        { encoding: 'utf-8', timeout: 5000 },
      );
      const nameMatch = spOut.match(/Chipset Model:\s*(.+)/);
      const coresMatch = spOut.match(/Total Number of Cores:\s*(\d+)/);
      if (nameMatch) {
        gpuName = nameMatch[1].trim();
        if (coresMatch) {
          gpuName += ` GPU (${coresMatch[1]} cores)`;
        }
      }
    } catch {
      // fallback to generic name
    }

    let temperature = 0;
    let gpuLoad = 0;
    let fanSpeed = 0;
    let powerDraw = 0;
    let memUsed = 0;
    let memTotal = memoryTotal;

    try {
      // Use createRequire to hide from webpack static analysis so it doesn't fail on non-mac platforms
      const nativeRequire = createRequire(import.meta.url);
      const ms = nativeRequire('macstats') as any;

      try {
        const gpuData = ms.getGpuDataSync();
        temperature = gpuData.temperature || 0;
        gpuLoad = gpuData.usage || 0;
      } catch {
        // ignore
      }

      try {
        const fanData = ms.getFanDataSync();
        const fanKeys = Object.keys(fanData);
        if (fanKeys.length > 0) {
          fanSpeed = fanData[fanKeys[0]].rpm || 0;
        }
      } catch {
        // ignore
      }

      try {
        const powerData = ms.getPowerDataSync();
        powerDraw = powerData.gpu || 0;
      } catch {
        // ignore
      }

      try {
        const ramData = ms.getRAMUsageSync();
        memUsed = ramData.used / (1024 * 1024);
        memTotal = ramData.total / (1024 * 1024);
      } catch {
        // ignore
      }
    } catch (error) {
      console.warn('macstats not available:', error);
    }

    return { name: gpuName, memUsed, memTotal, gpuLoad, temperature, fanSpeed, powerDraw };
  } catch {
    return null;
  }
}

export async function GET() {
  try {
    // Get platform
    const platform = os.platform();
    const isWindows = platform === 'win32';
    const isMac = platform === 'darwin';

    if (isMac) {
      const macGpu = await getMacGpuInfo();
      if (macGpu) {
        return NextResponse.json({
          hasNvidiaSmi: false,
          isMac: true,
          gpus: [
            {
              index: 0,
              name: macGpu.name,
              driverVersion: 'macOS',
              temperature: Math.round(macGpu.temperature),
              utilization: {
                gpu: macGpu.gpuLoad,
                memory: macGpu.memTotal > 0 ? Math.round((macGpu.memUsed / macGpu.memTotal) * 100) : 0,
              },
              memory: {
                total: Math.round(macGpu.memTotal),
                free: Math.round(macGpu.memTotal - macGpu.memUsed),
                used: Math.round(macGpu.memUsed),
              },
              power: { draw: macGpu.powerDraw, limit: 0 },
              clocks: { graphics: 0, memory: 0 },
              fan: { speed: macGpu.fanSpeed },
            },
          ],
        });
      }
      return NextResponse.json({
        hasNvidiaSmi: false,
        isMac: true,
        gpus: [],
        error: 'Could not read Mac GPU stats',
      });
    }

    // Check if nvidia-smi is available
    const hasNvidiaSmi = await checkNvidiaSmi(isWindows);

    if (hasNvidiaSmi) {
      const gpuStats = await getNvidiaGpuStats(isWindows);
      return NextResponse.json({
        hasNvidiaSmi: true,
        gpus: gpuStats,
      });
    }

    // Check if rocm-smi is available (AMD ROCm)
    const hasRocmSmi = await checkRocmSmi();
    if (hasRocmSmi) {
      const gpuStats = await getRocmGpuStats();
      return NextResponse.json({
        hasNvidiaSmi: false,
        hasRocmSmi: true,
        gpus: gpuStats,
      });
    }

    // No GPU tools available
    return NextResponse.json({
      hasNvidiaSmi: false,
      gpus: [],
      error: 'No GPU monitoring tools found (nvidia-smi or rocm-smi)',
    });
  } catch (error) {
    console.error('Error fetching GPU stats:', error);
    return NextResponse.json(
      {
        hasNvidiaSmi: false,
        gpus: [],
        error: `Failed to fetch GPU stats: ${error instanceof Error ? error.message : String(error)}`,
      },
      { status: 500 },
    );
  }
}

async function checkNvidiaSmi(isWindows: boolean): Promise<boolean> {
  try {
    if (isWindows) {
      await execAsync('nvidia-smi -L');
    } else {
      await execAsync('which nvidia-smi');
    }
    return true;
  } catch {
    return false;
  }
}

async function checkRocmSmi(): Promise<boolean> {
  try {
    // Check common ROCm paths
    const result = await execAsync('which rocm-smi || test -x /opt/rocm/bin/rocm-smi && echo /opt/rocm/bin/rocm-smi');
    return result.stdout.trim().length > 0;
  } catch {
    return false;
  }
}

async function getRocmSmiPath(): Promise<string> {
  try {
    const result = await execAsync('which rocm-smi');
    return result.stdout.trim() || '/opt/rocm/bin/rocm-smi';
  } catch {
    return '/opt/rocm/bin/rocm-smi';
  }
}

async function getNvidiaGpuStats(isWindows: boolean) {
  const command =
    'nvidia-smi --query-gpu=index,name,driver_version,temperature.gpu,utilization.gpu,utilization.memory,memory.total,memory.free,memory.used,power.draw,power.limit,clocks.current.graphics,clocks.current.memory,fan.speed --format=csv,noheader,nounits';

  const { stdout } = await execAsync(command, {
    env: { ...process.env, CUDA_DEVICE_ORDER: 'PCI_BUS_ID' },
  });

  const gpus = stdout
    .trim()
    .split('\n')
    .map(line => {
      const [
        index,
        name,
        driverVersion,
        temperature,
        gpuUtil,
        memoryUtil,
        memoryTotal,
        memoryFree,
        memoryUsed,
        powerDraw,
        powerLimit,
        clockGraphics,
        clockMemory,
        fanSpeed,
      ] = line.split(', ').map(item => item.trim());

      return {
        index: parseInt(index),
        name,
        driverVersion,
        temperature: parseInt(temperature),
        utilization: {
          gpu: parseInt(gpuUtil),
          memory: parseInt(memoryUtil),
        },
        memory: {
          total: parseInt(memoryTotal),
          free: parseInt(memoryFree),
          used: parseInt(memoryUsed),
        },
        power: {
          draw: parseFloat(powerDraw),
          limit: parseFloat(powerLimit),
        },
        clocks: {
          graphics: parseInt(clockGraphics),
          memory: parseInt(clockMemory),
        },
        fan: {
          speed: parseInt(fanSpeed) || 0,
        },
      };
    });

  return gpus;
}

async function getRocmGpuStats() {
  const rocmSmi = await getRocmSmiPath();

  // Use rocm-smi to get comprehensive GPU stats
  const command = `${rocmSmi} --showproductname --showuse --showmeminfo all --showtemp --showpower --csv`;

  const { stdout } = await execAsync(command);

  // Parse CSV output from rocm-smi
  const lines = stdout.trim().split('\n');
  if (lines.length < 2) {
    return [];
  }

  // Parse header to find column indices
  const headers = lines[0].split(',').map(h => h.trim());

  const gpus = lines.slice(1).map(line => {
    const values = line.split(',').map(v => v.trim());

    const getVal = (name: string): string => {
      const idx = headers.findIndex(h => h.toLowerCase().includes(name.toLowerCase()));
      return idx >= 0 ? values[idx] : '';
    };

    // Parse device index from "card0", "card1", etc.
    const deviceStr = getVal('device');
    const index = parseInt(deviceStr.replace('card', '')) || 0;

    // Build GPU name from Card Series + Card Model (filter out hex-only model IDs)
    const cardSeries = getVal('Card Series');
    const cardModel = getVal('Card Model');
    const isHexId = /^0x[0-9a-fA-F]+$/.test(cardModel);
    const name = [cardSeries, isHexId ? '' : cardModel].filter(Boolean).join(' ') || 'AMD GPU';

    const gfxVersion = getVal('GFX Version');

    // Temperature
    const temperature = parseFloat(getVal('Temperature')) || 0;

    // GPU utilization
    const gpuUtil = parseFloat(getVal('GPU use')) || 0;

    // Memory: use GTT (system-visible memory, relevant for APUs and dGPUs)
    // Fall back to VRAM if GTT not available
    const memTotal =
      parseFloat(getVal('GTT Total Memory')) ||
      parseFloat(getVal('VRAM Total Memory')) ||
      0;
    const memUsed =
      parseFloat(getVal('GTT Total Used Memory')) ||
      parseFloat(getVal('VRAM Total Used Memory')) ||
      0;
    const memTotalMB = Math.round(memTotal / (1024 * 1024));
    const memUsedMB = Math.round(memUsed / (1024 * 1024));
    const memFreeMB = memTotalMB - memUsedMB;
    const memUtil = memTotalMB > 0 ? Math.round((memUsedMB / memTotalMB) * 100) : 0;

    // Power
    const powerDraw = parseFloat(getVal('Power')) || 0;

    return {
      index,
      name,
      driverVersion: gfxVersion || 'ROCm',
      temperature: Math.round(temperature),
      utilization: {
        gpu: Math.round(gpuUtil),
        memory: memUtil,
      },
      memory: {
        total: memTotalMB,
        free: memFreeMB,
        used: memUsedMB,
      },
      power: {
        draw: Math.round(powerDraw * 10) / 10,
        limit: 0, // rocm-smi doesn't report power limit easily
      },
      clocks: {
        graphics: 0, // Would need separate --showclocks call
        memory: 0,
      },
      fan: {
        speed: 0, // Often not available on integrated GPUs
      },
    };
  });

  return gpus;
}
