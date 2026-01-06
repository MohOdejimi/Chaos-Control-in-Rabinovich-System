function add(a,b){ return a.map((v,i)=>v + (b[i] ?? 0)); }
function mulScalar(a,s){ return a.map(v=>v*s); }

// RK4 integrator for vector state
function rk4Step(f, t, y, dt, params, u=0) {
  const k1 = f(t, y, params, u);
  const k2 = f(t + dt/2, add(y, mulScalar(k1, dt/2)), params, u);
  const k3 = f(t + dt/2, add(y, mulScalar(k2, dt/2)), params, u);
  const k4 = f(t + dt, add(y, mulScalar(k3, dt)), params, u);
  const sum = k1.map((v,i)=> v + 2*k2[i] + 2*k3[i] + k4[i]);
  return add(y, mulScalar(sum, dt/6));
}

function rabinovich(t, state, params, u=0) {
  const x1 = state[0], x2 = state[1], x3 = state[2];
  const a = params.a, b = params.b, d = params.d, h = params.h;
  return [
    -a * x1 + h * x2 + x2 * x3,
    h * x1 - b * x2 - x1 * x3 + u,
    -d * x3 + x1 * x2
  ];
}

function passiveController(state, alpha, v = 0) {
  return -alpha * state[1] + v;
}


function simulateRabinovich({ control=false, alpha=0, dt=0.001, tEnd=100, controlOnAt=50 }) {
  const steps = Math.floor(tEnd / dt);
  let state = [1, 0.5, -1]; 
  const params = { a:4, b:1, d:1, h:6.75 };

  const out = { time: [], x1: [], x2: [], x3: [] };
  let t = 0;
  for (let i=0; i<steps; i++) {
    out.time.push(t);
    out.x1.push(state[0]);
    out.x2.push(state[1]);
    out.x3.push(state[2]);

    let u = 0;
    if (control && t >= controlOnAt) u = passiveController(state, alpha, 0);

    state = rk4Step(rabinovich, t, state, dt, params, u);
    t += dt;
  }
  return out;
}

function computeLyapunovTimeSeries({
  dt = 0.001,
  tEnd = 100,
  control = false,
  alpha = 0,
  controlOnAt = 50,
  transient = 20,
  sampleInterval = 0.2
}) {

  const steps = Math.floor(tEnd / dt);
  const params = { a:4, b:1, d:1, h:6.75 };

  let state = [1,0.5,-1];
  let t = 0;


  let Q = [
    [1,0,0],
    [0,1,0],
    [0,0,1]
  ];

  let leSum = [0,0,0];

  const times = [];
  const le1 = [], le2 = [], le3 = [];

  const sampleSteps = Math.max(1, Math.floor(sampleInterval / dt));

  
  function gramSchmidtQR(A) {
    let Q = [[0,0,0],[0,0,0],[0,0,0]];
    let R = [[0,0,0],[0,0,0],[0,0,0]];

    for (let i = 0; i < 3; i++) {
      let v = A[i].slice();

      for (let j = 0; j < i; j++) {
        let dot = 0;
        for (let k = 0; k < 3; k++) dot += v[k] * Q[j][k];
        R[j][i] = dot;
        for (let k = 0; k < 3; k++) v[k] -= dot * Q[j][k];
      }

      let norm = Math.sqrt(v.reduce((s,x)=>s + x*x, 0));
      if (norm < 1e-12) norm = 1e-12;

      R[i][i] = norm;
      for (let k = 0; k < 3; k++) Q[i][k] = v[k] / norm;
    }

    return { Q, R };
  }


  function tangentRK4(q, J, dt) {
    function mul(J, v) {
      return [
        J[0][0]*v[0] + J[0][1]*v[1] + J[0][2]*v[2],
        J[1][0]*v[0] + J[1][1]*v[1] + J[1][2]*v[2],
        J[2][0]*v[0] + J[2][1]*v[1] + J[2][2]*v[2]
      ];
    }

    let k1 = mul(J, q);
    let k2 = mul(J, q.map((v,i)=>v + 0.5*dt*k1[i]));
    let k3 = mul(J, q.map((v,i)=>v + 0.5*dt*k2[i]));
    let k4 = mul(J, q.map((v,i)=>v + dt*k3[i]));

    return q.map((v,i)=>v + (dt/6)*(k1[i] + 2*k2[i] + 2*k3[i] + k4[i]));
  }


  for (let i=0; i<steps; i++) {

    let u = 0;
    if (control && t >= controlOnAt)
      u = passiveController(state, alpha, 0);

    state = rk4Step(rabinovich, t, state, dt, params, u);

    const [x1,x2,x3] = state;
    const {a,b,d,h} = params;

    const J = [
      [-a,  h + x3,  x2],
      [ h - x3, -b, -x1],
      [ x2,  x1, -d]
    ];

    let Qnew = Q.map(q => tangentRK4(q, J, dt));
    let { Q:Qortho, R } = gramSchmidtQR(Qnew);
    Q = Qortho;

    if (t > transient) {
      for (let k = 0; k < 3; k++)
        leSum[k] += Math.log(R[k][k]);
    }

    if (i % sampleSteps === 0 && t > transient) {
      let elapsed = t - transient;
      times.push(t);
      le1.push(leSum[0] / elapsed);
      le2.push(leSum[1] / elapsed);
      le3.push(leSum[2] / elapsed);
    }

    t += dt;
  }

  return { times, le1, le2, le3 };
}


window.onload = function() {
  const dt = 0.001;
  const tEnd = 100;
  const controlOnAt = 50; 

  const dataUn = simulateRabinovich({ control:false, dt, tEnd, controlOnAt });

  Plotly.newPlot('fig1', [
    { x: dataUn.time, y: dataUn.x1, mode:'lines', name:'x1' },
    { x: dataUn.time, y: dataUn.x2, mode:'lines', name:'x2' },
    { x: dataUn.time, y: dataUn.x3, mode:'lines', name:'x3' }
  ], { title: 'Fig 4.1 — Uncontrolled Time Series (x1, x2, x3)', xaxis:{title:'t'}, yaxis:{title:'states'} });

  Plotly.newPlot('fig2', [
    { x: dataUn.x2, y: dataUn.x3, mode:'lines', name:'Trajectory' }
  ], { title:'Fig 4.2 — Uncontrolled Phase Portrait (x3 vs x2)', xaxis:{title:'x2'}, yaxis:{title:'x3'} });

  Plotly.newPlot('fig3', [
    { x: dataUn.x1, y: dataUn.x3, mode:'lines', name:'Trajectory' }
  ], { title:'Fig 4.3 — Uncontrolled Phase Portrait (x3 vs x1)', xaxis:{title:'x1'}, yaxis:{title:'x3'} });

  Plotly.newPlot('fig4', [
    { x: dataUn.x1, y: dataUn.x2, mode:'lines', name:'Trajectory' }
  ], { title:'Fig 4.4 — Uncontrolled Phase Portrait (x2 vs x1)', xaxis:{title:'x1'}, yaxis:{title:'x2'} });

  const dataC1 = simulateRabinovich({ control:true, alpha:1, dt, tEnd, controlOnAt });
  const dataC5 = simulateRabinovich({ control:true, alpha:5, dt, tEnd, controlOnAt });
  const dataC10 = simulateRabinovich({ control:true, alpha:10, dt, tEnd, controlOnAt });

  Plotly.newPlot('fig5', [
    { x: dataC1.time, y: dataC1.x1, mode:'lines', name:'x1 (α=1)' },
    { x: dataC5.time, y: dataC5.x1, mode:'lines', name:'x1 (α=5)' },
    { x: dataC10.time, y: dataC10.x1, mode:'lines', name:'x1 (α=10)' }
  ], { title:'Fig 4.5 — Controlled Time Series (x1) for α = 1,5,10', xaxis:{title:'t'}, yaxis:{title:'x1'} });

  Plotly.newPlot('fig6', [
    { x: dataC1.time, y: dataC1.x2, mode:'lines', name:'x2 (α=1)' },
    { x: dataC5.time, y: dataC5.x2, mode:'lines', name:'x2 (α=5)' },
    { x: dataC10.time, y: dataC10.x2, mode:'lines', name:'x2 (α=10)' }
  ], {
    title:'Fig 4.6 — Controlled Time Series (x2) for α = 1,5,10',
    xaxis:{title:'t'},
    yaxis:{title:'x2'},
    shapes: [
    
      {
        type: 'rect',
        x0: controlOnAt, x1: controlOnAt + 5,
        y0: Math.min(...dataC1.x2.slice( Math.floor((controlOnAt/ tEnd)*dataC1.x2.length), Math.floor(((controlOnAt+5)/ tEnd)*dataC1.x2.length) )),
        y1: Math.max(...dataC1.x2.slice( Math.floor((controlOnAt/ tEnd)*dataC1.x2.length), Math.floor(((controlOnAt+5)/ tEnd)*dataC1.x2.length) )),
        line: { dash: 'dot', width:1 }
      }
    ]
  });

  function zoomRegion(data, tmin, tmax) {
    const resT = [], resX = [];
    for (let i=0;i<data.time.length;i++){
      if (data.time[i] >= tmin && data.time[i] <= tmax) {
        resT.push(data.time[i]);
        resX.push(data.x2[i]);
      }
    }
    return { time: resT, x2: resX };
  }

  const z1 = zoomRegion(dataC1, controlOnAt, controlOnAt + 5);
  const z5 = zoomRegion(dataC5, controlOnAt, controlOnAt + 5);
  const z10= zoomRegion(dataC10, controlOnAt, controlOnAt + 5);

  Plotly.newPlot('fig6_inset', [
    { x: z1.time, y: z1.x2, mode:'lines', name:'α=1' },
    { x: z5.time, y: z5.x2, mode:'lines', name:'α=5' },
    { x: z10.time, y: z10.x2, mode:'lines', name:'α=10' }
  ], {
    title: `Inset: Zoom t=[${controlOnAt}, ${controlOnAt+5}]`,
    margin: { t:30, r:10, l:40, b:40 },
    xaxis:{title:'t'}, yaxis:{title:'x2'}
  });

  Plotly.newPlot('fig7', [
    { x: dataC1.x1, y: dataC1.x3, mode:'lines', name:'α=1' },
    { x: dataC5.x1, y: dataC5.x3, mode:'lines', name:'α=5' },
    { x: dataC10.x1, y: dataC10.x3, mode:'lines', name:'α=10' }
  ], { title:'Fig 4.7 — Controlled Phase Portraits (x3 vs x1)', xaxis:{title:'x1'}, yaxis:{title:'x3'} });

  const lyapUn = computeLyapunovTimeSeries({ dt:0.001, tEnd:100, control:false, alpha:0, controlOnAt });
  const lyapC10= computeLyapunovTimeSeries({ dt:0.001, tEnd:100, control:true, alpha:10, controlOnAt });

  Plotly.newPlot('figLyap', [
    { x: lyapUn.times, y: lyapUn.le1, mode:'lines', name:'λ1 (uncontrolled)' },
    { x: lyapUn.times, y: lyapUn.le2, mode:'lines', name:'λ2 (uncontrolled)' },
    { x: lyapUn.times, y: lyapUn.le3, mode:'lines', name:'λ3 (uncontrolled)' },
    { x: lyapC10.times, y: lyapC10.le1, mode:'lines', name:'λ1 (controlled α=10)', line: { dash:'dot' } },
    { x: lyapC10.times, y: lyapC10.le2, mode:'lines', name:'λ2 (controlled α=10)', line: { dash:'dot' } },
    { x: lyapC10.times, y: lyapC10.le3, mode:'lines', name:'λ3 (controlled α=10)', line: { dash:'dot' } }
  ], { title:'Fig 4.8 — Lyapunov Exponents vs Time', xaxis:{title:'t'}, yaxis:{title:'Lyapunov exponents'} });
};
