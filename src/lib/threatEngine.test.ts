import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyConfigToPythonSource,
  computeKpis,
  createInitialTrackerState,
  DEFAULT_CONFIG,
  DEFAULT_DEPARTMENT_EMAILS,
  evaluateFrameDetections,
  filterIncidents,
  formatSecurityAlertEmailPreview,
  getCooldownRemainingSec,
  isValidEmail,
  resolveDepartment,
  resolveDepartmentEmail,
  SEED_INCIDENTS,
  type FrameDetection,
} from './threatEngine';

test('resolveDepartment routes all required threat classes to exact agencies', () => {
  assert.equal(resolveDepartment('gun'), 'Police & Armed Security');
  assert.equal(resolveDepartment('RIFLE'), 'Police & Armed Security');
  assert.equal(resolveDepartment('pistol'), 'Police & Armed Security');
  assert.equal(resolveDepartment('knife'), 'Police & Armed Security');
  assert.equal(resolveDepartment('scissors'), 'Police & Armed Security');
  assert.equal(resolveDepartment('fire'), 'Fire & Rescue Brigade');
  assert.equal(resolveDepartment('smoke'), 'Fire & Rescue Brigade');
  assert.equal(resolveDepartment('fallen_person'), 'Medical & Ambulance Unit');
  assert.equal(resolveDepartment('fallen person'), 'Medical & Ambulance Unit');
  assert.equal(resolveDepartment('unattended_bag'), 'Bomb Squad & Control Room');
  assert.equal(resolveDepartment('unknown_object'), 'Central Security Command');
});

test('department Gmail routing and email format validation work cleanly', () => {
  assert.equal(
    resolveDepartmentEmail('Police & Armed Security', DEFAULT_DEPARTMENT_EMAILS),
    'police.security.alerts@gmail.com',
  );
  assert.equal(
    resolveDepartmentEmail('Fire & Rescue Brigade', {
      ...DEFAULT_DEPARTMENT_EMAILS,
      'Fire & Rescue Brigade': 'city.fire.ops@gmail.com',
    }),
    'city.fire.ops@gmail.com',
  );

  assert.equal(isValidEmail('manish.alerts@gmail.com'), true);
  assert.equal(isValidEmail('invalid-email'), false);
  assert.equal(isValidEmail('missing@domain'), false);
  assert.equal(isValidEmail(''), false);

  const preview = formatSecurityAlertEmailPreview(SEED_INCIDENTS[0], 'sender.ops@gmail.com');
  assert.equal(preview.from, 'sender.ops@gmail.com');
  assert.equal(preview.to, 'police.security.alerts@gmail.com');
  assert.match(preview.subject, /\[SECURITY ALERT #104\] KNIFE Detected/);
  assert.match(preview.body, /Police & Armed Security/);
});

test('temporal persistence requires N consecutive frames and resets on dropped frame', () => {
  const cfg = { confidenceThreshold: 0.45, persistenceFrames: 3, alertCooldownSeconds: 30 };
  const knifeDet: FrameDetection[] = [
    {
      id: 'd1',
      label: 'knife',
      confidence: 0.86,
      bbox: { x: 0.2, y: 0.2, w: 0.1, h: 0.1 },
      isThreat: true,
      department: 'Police & Armed Security',
    },
  ];

  let state = createInitialTrackerState();
  let out = evaluateFrameDetections(state, knifeDet, cfg, 1000);
  assert.equal(out.triggered.length, 0);
  assert.equal(out.nextState.streaks.knife, 1);

  out = evaluateFrameDetections(out.nextState, knifeDet, cfg, 1100);
  assert.equal(out.triggered.length, 0);
  assert.equal(out.nextState.streaks.knife, 2);

  out = evaluateFrameDetections(out.nextState, [], cfg, 1200);
  assert.equal(out.triggered.length, 0);
  assert.equal(out.nextState.streaks.knife, 0);

  state = out.nextState;
  out = evaluateFrameDetections(state, knifeDet, cfg, 1300);
  assert.equal(out.triggered.length, 0);
  out = evaluateFrameDetections(out.nextState, knifeDet, cfg, 1400);
  assert.equal(out.triggered.length, 0);
  out = evaluateFrameDetections(out.nextState, knifeDet, cfg, 1500);
  assert.equal(out.triggered.length, 1);
  assert.equal(out.triggered[0].department, 'Police & Armed Security');
  assert.equal(out.triggered[0].threatType, 'knife');
});

test('per-class cooldown blocks duplicate alerts while allowing distinct threat classes', () => {
  const cfg = { confidenceThreshold: 0.45, persistenceFrames: 1, alertCooldownSeconds: 30 };
  const fireDet: FrameDetection[] = [
    {
      id: 'f1',
      label: 'fire',
      confidence: 0.91,
      bbox: { x: 0.4, y: 0.4, w: 0.15, h: 0.2 },
      isThreat: true,
      department: 'Fire & Rescue Brigade',
    },
  ];
  const bagDet: FrameDetection[] = [
    {
      id: 'b1',
      label: 'unattended_bag',
      confidence: 0.8,
      bbox: { x: 0.6, y: 0.6, w: 0.1, h: 0.1 },
      isThreat: true,
      department: 'Bomb Squad & Control Room',
    },
  ];

  let out = evaluateFrameDetections(createInitialTrackerState(), fireDet, cfg, 10_000);
  assert.equal(out.triggered.length, 1);

  assert.equal(getCooldownRemainingSec(out.nextState, 'fire', 30, 25_000), 15);
  out = evaluateFrameDetections(out.nextState, fireDet, cfg, 25_000);
  assert.equal(out.triggered.length, 0);

  out = evaluateFrameDetections(out.nextState, bagDet, cfg, 26_000);
  assert.equal(out.triggered.length, 1);
  assert.equal(out.triggered[0].department, 'Bomb Squad & Control Room');

  out = evaluateFrameDetections(out.nextState, fireDet, cfg, 40_000);
  assert.equal(out.triggered.length, 1);
  assert.equal(out.triggered[0].threatType, 'fire');
});

test('computeKpis and filterIncidents handle populated and empty states accurately', () => {
  const emptyKpis = computeKpis([]);
  assert.equal(emptyKpis.totalThreats, 0);
  assert.equal(emptyKpis.mostFrequentThreat, 'None');

  const kpis = computeKpis(SEED_INCIDENTS);
  assert.equal(kpis.totalThreats, 4);
  assert.equal(kpis.activeZones, 4);
  assert.equal(kpis.departmentsAlerted, 4);

  const fireOnly = filterIncidents(SEED_INCIDENTS, {
    department: 'Fire & Rescue Brigade',
    threatType: 'ALL',
    cameraZone: 'ALL',
    minConfidence: 0,
    searchQuery: '',
  });
  assert.equal(fireOnly.length, 1);
  assert.equal(fireOnly[0].threatType, 'smoke');
});

test('applyConfigToPythonSource reflects modified config and department Gmail addresses cleanly', () => {
  const sample = [
    'CAMERA_ZONE: str = os.getenv("CAMERA_ZONE", "Main Plaza - Gate North")',
    'CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.45"))',
    'USE_SAHI: bool = os.getenv("USE_SAHI", "false").lower() in ("1", "true", "yes")',
    'SMTP_SENDER_EMAIL: str = os.getenv("SMTP_SENDER_EMAIL", "")',
    '"Police & Armed Security": os.getenv("POLICE_ALERT_EMAIL", "police.security.alerts@gmail.com")',
  ].join('\n');

  const updated = applyConfigToPythonSource(sample, {
    ...DEFAULT_CONFIG,
    cameraZone: 'Terminal 2 Security Gate',
    confidenceThreshold: 0.62,
    useSahi: true,
    senderEmail: 'campus.alerts@gmail.com',
    departmentEmails: {
      ...DEFAULT_DEPARTMENT_EMAILS,
      'Police & Armed Security': 'campus.police.desk@gmail.com',
    },
  });

  assert.match(updated, /Terminal 2 Security Gate/);
  assert.match(updated, /"0\.62"/);
  assert.match(updated, /"true"/);
  assert.match(updated, /campus\.alerts@gmail\.com/);
  assert.match(updated, /campus\.police\.desk@gmail\.com/);
});
