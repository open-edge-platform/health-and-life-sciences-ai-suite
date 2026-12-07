import React, { useEffect, useState } from 'react';
import { useAppSelector } from '../../redux/hooks';
import Accordion from '../common/Accordion';
import { Line } from 'react-chartjs-2';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
} from 'chart.js';
import '../../assets/css/ResourceUtilizationAccordion.css';
import '../../assets/css/RightPanel.css';
import type { InferenceStats, PlatformTelemetry } from '../../services/api';

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
);

const MODEL_LABELS: Record<string, string> = {
  'ai-ecg': 'AI-ECG',
  '3d-pose': '3D Pose',
  rppg: 'rPPG',
};

const MODEL_COLORS: Record<string, string> = {
  'ai-ecg': 'rgb(255, 159, 64)',
  '3d-pose': 'rgb(54, 162, 235)',
  rppg: 'rgb(153, 102, 255)',
};

const formatMs = (value?: number) => (value === undefined ? '--' : value.toFixed(1));

export function ResourceUtilizationAccordion() {
  const resourceMetrics = useAppSelector((state) => state.metrics.resources);
  const telemetry: PlatformTelemetry = useAppSelector((state) => state.metrics.telemetry);
  const lastUpdated = useAppSelector((state) => state.metrics.lastUpdated);
  const hasMetricsSnapshot = lastUpdated !== null;
  
  const [resourceData, setResourceData] = useState<any>({
    cpu_utilization: [],
    gpu_utilization: [],
    memory: [],
    power: [],
    npu_utilization: []
  });

  useEffect(() => {
    if (resourceMetrics && lastUpdated) {
      setResourceData(resourceMetrics);
    }
  }, [resourceMetrics, lastUpdated]);

  const chartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    scales: {
      y: {
        beginAtZero: true,
        max: 100,
        title: {
          display: true,
          text: 'Utilization (%)',
        },
      },
      x: {
        display: true,
        ticks: {
          maxRotation: 0,
          autoSkip: true,
          maxTicksLimit: 10,
        },
      },
    },
    plugins: {
      legend: {
        display: true,
        position: 'top' as const,
      },
    },
  };

  // Collector and model services send zone-less ISO timestamps in container time (UTC);
  // without a suffix the browser would read them as local time.
  const formatTimestamp = (ts: string) => {
    const hasZone = /(Z|[+-]\d{2}:?\d{2})$/i.test(ts);
    const date = new Date(hasZone ? ts : `${ts}Z`);
    return isNaN(date.getTime()) ? ts : date.toLocaleTimeString();
  };

  // CPU Chart
  const cpuChartData = {
    labels: resourceData.cpu_utilization.map((item: any) => formatTimestamp(item[0])),
    datasets: [{
      label: 'CPU %',
      data: resourceData.cpu_utilization.map((item: any) => item[1]),
      borderColor: 'rgb(54, 162, 235)',
      backgroundColor: 'rgba(54, 162, 235, 0.5)',
      tension: 0.4,
    }],
  };

  // GPU Chart (take first GPU value if multiple)
  const gpuChartData = {
    labels: resourceData.gpu_utilization.map((item: any) => formatTimestamp(item[0])),
    datasets: [{
      label: 'GPU %',
      data: resourceData.gpu_utilization.map((item: any) => item[1] || 0),
      borderColor: 'rgb(75, 192, 192)',
      backgroundColor: 'rgba(75, 192, 192, 0.5)',
      tension: 0.4,
    }],
  };

  // Memory Chart (use percentage which is item[4])
  const memoryChartData = {
    labels: resourceData.memory.map((item: any) => formatTimestamp(item[0])),
    datasets: [{
      label: 'Memory %',
      data: resourceData.memory.map((item: any) => item[4] || 0),
      borderColor: 'rgb(255, 99, 132)',
      backgroundColor: 'rgba(255, 99, 132, 0.5)',
      tension: 0.4,
    }],
  };

  // NPU Chart
  const npuSeries = hasMetricsSnapshot
    ? (resourceData.npu_utilization.length > 0
        ? resourceData.npu_utilization
        : (() => {
            const fallbackTimestamps =
              resourceData.cpu_utilization.length > 0
                ? resourceData.cpu_utilization.map((item: any) => item[0])
                : resourceData.memory.length > 0
                  ? resourceData.memory.map((item: any) => item[0])
                  : [new Date().toISOString()];

            return fallbackTimestamps.map((timestamp: string) => [timestamp, 0]);
          })())
    : [];

  const npuChartData = {
    labels: npuSeries.map((item: any) => formatTimestamp(item[0])),
    datasets: [{
      label: 'NPU %',
      data: npuSeries.map((item: any) => item[1] || 0),
      borderColor: 'rgb(153, 102, 255)',
      backgroundColor: 'rgba(153, 102, 255, 0.5)',
      tension: 0.4,
    }],
  };

  const unboundedChartOptions = (yTitle: string) => ({
    ...chartOptions,
    scales: {
      ...chartOptions.scales,
      y: { beginAtZero: true, title: { display: true, text: yTitle } },
    },
  });

  // Memory bandwidth (collector /metrics mem_bandwidth: Intel PCM DRAM READ/WRITE, GB/s)
  const memBandwidth: Array<[string, number, number]> = resourceData.mem_bandwidth ?? [];
  const memBandwidthChartData = {
    labels: memBandwidth.map((item) => formatTimestamp(item[0])),
    datasets: [
      {
        label: 'Read GB/s',
        data: memBandwidth.map((item) => item[1]),
        borderColor: 'rgb(255, 159, 64)',
        backgroundColor: 'rgba(255, 159, 64, 0.5)',
        tension: 0.4,
      },
      {
        label: 'Write GB/s',
        data: memBandwidth.map((item) => item[2]),
        borderColor: 'rgb(201, 203, 207)',
        backgroundColor: 'rgba(201, 203, 207, 0.5)',
        tension: 0.4,
      },
    ],
  };

  // Per-model inference latency (per-second averages, shared time axis)
  const inferenceEntries: Array<[string, InferenceStats]> = Object.entries(telemetry.inference);
  const latencyTimestamps = Array.from(
    new Set(inferenceEntries.flatMap(([, stats]) => (stats.samples ?? []).map((s) => s[0])))
  ).sort();
  const latencyChartData = {
    labels: latencyTimestamps.map(formatTimestamp),
    datasets: inferenceEntries
      .filter(([, stats]) => (stats.samples ?? []).length > 0)
      .map(([name, stats]) => {
        const byTimestamp = new Map(stats.samples!.map((s) => [s[0], s[1]] as [string, number]));
        const color = MODEL_COLORS[name] ?? 'rgb(75, 192, 192)';
        return {
          label: `${MODEL_LABELS[name] ?? name} · ${stats.device ?? ''}`,
          data: latencyTimestamps.map((ts) => byTimestamp.get(ts) ?? null),
          borderColor: color,
          backgroundColor: color,
          spanGaps: true,
          tension: 0.4,
        };
      }),
  };

  return (
    <Accordion title="Resource Utilization" defaultOpen>
      <div className="resource-utilization-content">
        {lastUpdated && (
          <p className="last-updated">
            Last updated: {new Date(lastUpdated).toLocaleTimeString()}
          </p>
        )}

        <div className="metrics-graphs">
          {/* CPU Chart */}
          <div className="graph-container">
            <h4>CPU Utilization</h4>
            <div style={{ height: '200px' }}>
              {resourceData.cpu_utilization.length > 0 ? (
                <Line data={cpuChartData} options={chartOptions} />
              ) : (
                <div className="no-data">Waiting for data...</div>
              )}
            </div>
          </div>

          {/* Memory Chart */}
          <div className="graph-container">
            <h4>Memory Utilization</h4>
            <div style={{ height: '200px' }}>
              {resourceData.memory.length > 0 ? (
                <Line data={memoryChartData} options={chartOptions} />
              ) : (
                <div className="no-data">Waiting for data...</div>
              )}
            </div>
          </div>

          {/* GPU Chart */}
          {resourceData.gpu_utilization.length > 0 && (
            <div className="graph-container">
              <h4>GPU Utilization</h4>
              <div style={{ height: '200px' }}>
                <Line data={gpuChartData} options={chartOptions} />
              </div>
            </div>
          )}

          {/* NPU Chart */}
          {hasMetricsSnapshot && (
            <div className="graph-container">
              <h4>NPU Utilization</h4>
              <div style={{ height: '200px' }}>
                <Line data={npuChartData} options={chartOptions} />
              </div>
            </div>
          )}

          {/* Memory Bandwidth Chart */}
          {memBandwidth.length > 0 && (
            <div className="graph-container">
              <h4>Memory Bandwidth</h4>
              <div style={{ height: '200px' }}>
                <Line data={memBandwidthChartData} options={unboundedChartOptions('GB/s')} />
              </div>
            </div>
          )}

          {/* Inference Latency Chart + per-model summary */}
          {inferenceEntries.length > 0 && (
            <div className="graph-container">
              <h4>Inference Latency</h4>
              <div style={{ height: '200px' }}>
                {latencyChartData.datasets.length > 0 ? (
                  <Line data={latencyChartData} options={unboundedChartOptions('Latency (ms)')} />
                ) : (
                  <div className="no-data">Waiting for data...</div>
                )}
              </div>
              <table className="latency-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Device</th>
                    <th>Last ms</th>
                    <th>p50 ms</th>
                    <th>p95 ms</th>
                    <th>Infer/s</th>
                  </tr>
                </thead>
                <tbody>
                  {inferenceEntries.map(([name, stats]) => (
                    <tr key={name}>
                      <td>
                        {MODEL_LABELS[name] ?? name}
                        {stats.batch_size && stats.batch_size > 1 ? ` (batch ${stats.batch_size})` : ''}
                      </td>
                      <td>{stats.device || '--'}</td>
                      {stats.status === 'active' ? (
                        <>
                          <td>{formatMs(stats.last)}</td>
                          <td>{formatMs(stats.p50)}</td>
                          <td>{formatMs(stats.p95)}</td>
                          <td>{formatMs(stats.throughput_per_s)}</td>
                        </>
                      ) : (
                        <td colSpan={4} className="latency-status">{stats.status}</td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </Accordion>
  );
}

export default ResourceUtilizationAccordion;
