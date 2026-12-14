import React from 'react';
import { useAppSelector } from '../../redux/hooks';
import Accordion from '../common/Accordion';
import { WORKLOADS, workloadDisplayName } from '../../constants';
import '../../assets/css/RightPanel.css';

const WorkloadStatusAccordion = () => {
  const isProcessing = useAppSelector((state) => state.app.isProcessing);
  const deviceSource = useAppSelector((state) => state.app.deviceSource);
  const aggregatorStatus = useAppSelector((state) => state.services.aggregator.status);
  const workloads = useAppSelector((state) => state.services.workloads);
  // ADD THIS:
  const workloadDevices = useAppSelector((state) => state.metrics.workloadDevices);

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'running':
        return '#28a745';
      case 'error':
        return '#dc3545';
      case 'stopped':
        return '#ffc107';
      default:
        return '#6c757d';
    }
  };

  // Workload ID -> key in the older "workloads" format and env key in the collector's /device-config.
  const deviceKeyMap: Record<string, { legacy: string; env: string }> = {
    'rppg': { legacy: 'rppg', env: 'RPPG_DEVICE' },
    'ai-ecg': { legacy: 'ai_ecg', env: 'ECG_DEVICE' },
    'mdpnp': { legacy: 'mdpnp', env: 'MDPNP_DEVICE' },
    '3d-pose': { legacy: 'pose_3d', env: 'POSE_3D_DEVICE' },
  };

  return (
  <Accordion title="Workload Devices" defaultOpen>
      <div className="configuration-metrics">
        {WORKLOADS.map((workload) => {
          const keys = deviceKeyMap[workload.id];
          const legacy = workloadDevices?.workloads?.[keys.legacy];
          const device = workloadDevices?.devices?.[keys.env] ?? legacy?.configured_device;
          const detail = workloadDevices?.resolved?.[keys.env] ?? legacy?.resolved_detail;

          return (
            <div
              key={workload.id}
              className="platform-configuration"
            >
              <h3>{workloadDisplayName(workload.id, workload.name, deviceSource)}</h3>

              {device ? (
                <>
                  <p title={detail}>
                    <strong>Device:</strong>{' '}
                    <span className="value">
                      {device}
                    </span>
                  </p>
                </>
              ) : (
                <p className="muted">No device information available</p>
              )}
            </div>
          );
        })}
      </div>
    </Accordion>
  );
};

export default WorkloadStatusAccordion;