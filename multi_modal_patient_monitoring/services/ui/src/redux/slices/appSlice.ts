// src/redux/slices/appSlice.ts
import { createSlice } from '@reduxjs/toolkit';
import type { PayloadAction } from '@reduxjs/toolkit';

export type AppView = 'workloads' | 'central';

interface AppState {
  projectName: string;
  isProcessing: boolean;
  isLocked: boolean;
  lockReason: string | null;
  expandedWorkload: string | null;
  view: AppView;
  // Bedside-device source reported by the aggregator: 'openice' | 'sdc'; null until known.
  deviceSource: string | null;
}

const initialState: AppState = {
  projectName: 'Health AI Suite',
  isProcessing: false, // Change to true to test "processing" UI
  isLocked: false,
  lockReason: null,
  expandedWorkload: null,
  view: 'workloads',
  deviceSource: null,
};


const appSlice = createSlice({
  name: 'app',
  initialState,
  reducers: {
    setProjectName: (state, action: PayloadAction<string>) => {
      state.projectName = action.payload;
    },
    startProcessing: (state) => {
      state.isProcessing = true;
    },
    stopProcessing: (state) => {
      state.isProcessing = false;
    },
    setStreamingLock: (state, action: PayloadAction<{ locked: boolean; reason?: string }>) => {
      state.isLocked = action.payload.locked;
      state.lockReason = action.payload.reason || null;
    },
    setExpandedWorkload: (state, action: PayloadAction<string | null>) => { // Add this reducer
      state.expandedWorkload = action.payload;
    },
    setView: (state, action: PayloadAction<AppView>) => {
      state.view = action.payload;
    },
    setDeviceSource: (state, action: PayloadAction<string | null>) => {
      if (state.deviceSource === action.payload) return;
      state.deviceSource = action.payload;
      // SDC opens on the central station; the other sources have no central station.
      state.view = action.payload === 'sdc' ? 'central' : 'workloads';
    },
  },
});

export const { setProjectName, startProcessing, stopProcessing, setStreamingLock, setExpandedWorkload, setView, setDeviceSource } = appSlice.actions;
export default appSlice.reducer;