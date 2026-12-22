import { createSlice, PayloadAction } from '@reduxjs/toolkit';
import type { InferenceStats } from '../../services/api';

interface MetricsState {
  platform: {
    Processor?: string;    // Was: processor
    NPU?: string;          // Was: npu
    iGPU?: string;         // Was: igpu
    Memory?: string;       // Was: memory
    Storage?: string;      // Was: storage
    OS?: string;           // Was: os
  } | null;
  
  // Collector /device-config: env key (e.g. RPPG_DEVICE) -> configured device and resolved hardware name.
  // "workloads" is the format of older collectors.
  workloadDevices: {
    devices?: Record<string, string>;
    resolved?: Record<string, string>;
    workloads?: Record<string, { env_key: string; configured_device: string; resolved_detail: string } | undefined>;
  } | null;
  resources: {
    cpu_utilization: Array<[string, number]>;
    gpu_utilization: Array<[string, number]>;
    memory: Array<[string, number, number, number, number]>;
    power: Array<[string, ...number[]]>;
    npu_utilization: Array<[string, number]>;
    // Undefined until /metrics reports it; stays undefined on collectors without memory bandwidth.
    mem_bandwidth?: Array<[string, number, number]>;
    inference: InferenceStats[];
  };
  lastUpdated: number | null;
}

const initialState: MetricsState = {
  platform: null,
  workloadDevices: null, // ADD THIS
  resources: {
    cpu_utilization: [],
    gpu_utilization: [],
    memory: [],
    power: [],
    npu_utilization: [],
    inference: [],
  },
  lastUpdated: null,
};

const metricsSlice = createSlice({
  name: 'metrics',
  initialState,
  reducers: {
    setPlatformInfo: (state, action: PayloadAction<any>) => {
      state.platform = action.payload;
    },
    // ADD THIS:
    setWorkloadDevices: (state, action: PayloadAction<any>) => {
      state.workloadDevices = action.payload;
    },
    setMetrics: (state, action: PayloadAction<any>) => {
      state.resources = {
        ...state.resources,
        ...action.payload,
      };
      state.lastUpdated = Date.now();
    },
    clearMetrics: (state) => {
      state.resources = initialState.resources;
      state.lastUpdated = null;
    },
  },
});

// ADD setWorkloadDevices to exports:
export const { setPlatformInfo, setWorkloadDevices, setMetrics, clearMetrics } = metricsSlice.actions;
export default metricsSlice.reducer;