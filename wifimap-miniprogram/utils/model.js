// 自动同步自 wifimap-next/model.js；请勿单独修改本文件。
/* RF Map Standard / Beta：与 rfmap/next_model.py 同公式的离线浏览器实现。 */
(function (root) {
  'use strict';
  const THRESHOLDS = [-80, -70, -60, -50];
  const GRADE_NAMES = ['很差', '较差', '一般', '好', '非常好'];
  const GRADE_COLORS = ['#c65f55', '#d99a55', '#ded58a', '#83b99a', '#27795f'];
  const FURNITURE = {
    cabinet:{label:'柜子',w:1.2,h:.6,loss_db:4}, wardrobe:{label:'衣柜',w:1.6,h:.6,loss_db:4},
    bed:{label:'床',w:2,h:1.8,loss_db:2}, sofa:{label:'沙发',w:2,h:.9,loss_db:2.5},
    chair:{label:'椅子',w:.5,h:.5,loss_db:.6}, table:{label:'桌子',w:1.4,h:.7,loss_db:1.5},
    toilet:{label:'马桶',w:.7,h:.6,loss_db:3}, bookshelf:{label:'书架',w:1.2,h:.35,loss_db:3},
    fridge:{label:'冰箱',w:.7,h:.7,loss_db:6}, washer:{label:'洗衣机',w:.6,h:.6,loss_db:2},
    bathtub:{label:'浴缸',w:1.7,h:.8,loss_db:2}, tv:{label:'电视柜',w:1.6,h:.4,loss_db:2},
    plant:{label:'绿植',w:.5,h:.5,loss_db:1}
  };
  const THIRD_PRIOR = {rssi_1m_dbm:-33.72397218598958,path_loss_exponent:.7145038792871445};
  function finite(v, label) { const n=Number(v); if(v===null||v===''||!Number.isFinite(n))throw new Error(label+' 必须是有限数值');return n; }
  function polygonArea(outline) { let a=0;for(let i=0;i<outline.length;i++){const p=outline[i],q=outline[(i+1)%outline.length];a+=p[0]*q[1]-q[0]*p[1];}return a/2; }
  function normalizeScene(project, mode) {
    if(mode!=='standard'&&mode!=='beta')throw new Error('未知预测模式');
    const raw=project.room||{},w=finite(raw.width_m??raw.w,'room.width_m'),h=finite(raw.depth_m??raw.h,'room.depth_m');
    if(w<.5||w>100||h<.5||h>100)throw new Error('户型宽深必须在 0.5–100 m 之间');
    const outline=(raw.outline||[[0,0],[w,0],[w,h],[0,h]]).map(p=>[finite(p[0],'outline.x'),finite(p[1],'outline.y')]);
    if(outline.length<3||Math.abs(polygonArea(outline))<.05)throw new Error('户型轮廓无效');
    const apRaw=project.ap||{},ap={x:finite(apRaw.x,'ap.x'),y:finite(apRaw.y,'ap.y')};
    if(ap.x<0||ap.x>w||ap.y<0||ap.y>h)throw new Error('AP 必须位于户型外接框内');
    const scene={room:{width_m:w,depth_m:h,outline:outline},ap:ap,walls:[],furniture:[],points:[]};
    ['walls','furniture'].forEach(category=>(project[category]||[]).forEach((raw,index)=>{
      const o={x:finite(raw.x,category+'['+index+'].x'),y:finite(raw.y,category+'['+index+'].y'),w:finite(raw.w,'w'),h:finite(raw.h,'h')};
      if(o.w<=0||o.h<=0||o.w>20||o.h>20)throw new Error('障碍物尺寸无效');
      o.angle_deg=((finite(raw.angle_deg||0,'angle_deg')%360)+360)%360;o.shape=raw.shape||'rect';
      if(!['rect','ellipse','circle'].includes(o.shape))throw new Error('障碍物 shape 无效');
      o.kind=String(raw.kind||(category==='walls'?'wall':'cabinet'));
      o.name=String(raw.name||(category==='walls'?'墙体':(FURNITURE[o.kind]||FURNITURE.cabinet).label));
      const loss=category==='walls'?8:(FURNITURE[o.kind]||FURNITURE.cabinet).loss_db;
      o.loss_db=finite(raw.loss_db??loss,'loss_db');if(o.loss_db<0||o.loss_db>40)throw new Error('单个障碍物衰减必须在 0–40 dB 之间');
      scene[category].push(o);
    }));
    const seen=new Set();
    (project.points||[]).forEach((raw,index)=>{
      const p={x:finite(raw.x,'points['+index+'].x'),y:finite(raw.y,'points['+index+'].y'),rssi_dbm:finite(raw.rssi_dbm??raw.rssi,'RSSI')};
      if(p.rssi_dbm< -120||p.rssi_dbm>0)throw new Error('RSSI 必须在 -120–0 dBm 之间');
      const key=p.x.toFixed(6)+','+p.y.toFixed(6);if(seen.has(key))throw new Error('实测点坐标重复：'+key);seen.add(key);
      if(!insideOrOn(p.x,p.y,outline))throw new Error('实测点位于户型轮廓外：'+key);
      scene.points.push(p);
    });
    if(mode==='beta'&&scene.points.length<3)throw new Error('Beta 至少需要 3 个实测点，建议分散布置 5–8 个');
    return scene;
  }
  function pointInPolygon(x,y,outline) {let inside=false;for(let i=0;i<outline.length;i++){const a=outline[i],b=outline[(i+1)%outline.length];if(a[1]===b[1])continue;if((a[1]>y)!==(b[1]>y)){const cross=(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0];if(x<cross)inside=!inside;}}return inside;}
  function insideOrOn(x,y,outline) {if(pointInPolygon(x,y,outline))return true;const e=1e-8;for(let i=0;i<outline.length;i++){const a=outline[i],b=outline[(i+1)%outline.length],cross=(x-a[0])*(b[1]-a[1])-(y-a[1])*(b[0]-a[0]);if(Math.abs(cross)<=e&&x>=Math.min(a[0],b[0])-e&&x<=Math.max(a[0],b[0])+e&&y>=Math.min(a[1],b[1])-e&&y<=Math.max(a[1],b[1])+e)return true;}return false;}
  function local(ap,x,y,o) {const a=o.angle_deg*Math.PI/180,c=Math.cos(a),s=Math.sin(a);function rotate(px,py){const dx=px-o.x,dy=py-o.y;return[c*dx+s*dy,-s*dx+c*dy];}return[...rotate(ap[0],ap[1]),...rotate(x,y)];}
  function segmentObjectHit(ap,x,y,o) {
    let[ax,ay,qx,qy]=local(ap,x,y,o);
    if(o.shape==='ellipse'||o.shape==='circle') {
      const rx=o.w/2,ry=o.h/2;ax/=rx;ay/=ry;qx/=rx;qy/=ry;const dx=qx-ax,dy=qy-ay,a=dx*dx+dy*dy;
      if(a<1e-16)return false;const b=2*(ax*dx+ay*dy),c=ax*ax+ay*ay-1,d=b*b-4*a*c;if(d<=1e-14)return false;
      const root=Math.sqrt(d),lo=(-b-root)/(2*a),hi=(-b+root)/(2*a);return hi>Math.max(lo,1e-7)&&lo<1-1e-7;
    }
    let lo=0,hi=1;
    for(const axis of [[ax,qx-ax,-o.w/2,o.w/2],[ay,qy-ay,-o.h/2,o.h/2]]) {
      const[origin,delta,low,high]=axis;if(Math.abs(delta)<1e-12){if(origin<low||origin>high)return false;continue;}
      const t0=(low-origin)/delta,t1=(high-origin)/delta;lo=Math.max(lo,Math.min(t0,t1));hi=Math.min(hi,Math.max(t0,t1));
    }
    return hi>Math.max(lo,1e-7)&&lo<1-1e-7;
  }
  function attenuationAt(scene,x,y) {let loss=0;const ap=[scene.ap.x,scene.ap.y];for(const o of [...scene.walls,...scene.furniture])if(segmentObjectHit(ap,x,y,o))loss+=o.loss_db;return loss;}
  function logDistanceAt(scene,x,y) {return Math.log10(Math.max(Math.hypot(x-scene.ap.x,y-scene.ap.y),1));}
  function standardPredict(scene,x,y,model) {const m=model||THIRD_PRIOR;return Number(m.rssi_1m_dbm)-10*Number(m.path_loss_exponent)*logDistanceAt(scene,x,y)-attenuationAt(scene,x,y);}
  function betaParameters(scene,exponent=null) {
    if(scene.points.length<3)throw new Error('Beta 至少需要 3 个实测点');
    const calibrate=n=>{const offsets=scene.points.map(p=>p.rssi_dbm+10*n*logDistanceAt(scene,p.x,p.y)+attenuationAt(scene,p.x,p.y)).sort((a,b)=>a-b),mid=Math.floor(offsets.length/2);return{rssi_1m_dbm:offsets.length%2?offsets[mid]:(offsets[mid-1]+offsets[mid])/2,path_loss_exponent:n,anchor_count:scene.points.length};};
    if(exponent!==null||scene.points.length<5)return calibrate(exponent===null?2:Number(exponent));
    let best=null;
    for(const n of [1.5,2,2.5,3,3.5,4]){
      const errors=[];
      for(let i=0;i<scene.points.length;i++){
        const held=scene.points[i],local={...scene,points:scene.points.filter((_,j)=>j!==i)};
        errors.push(Math.abs(betaPredictFixed(local,held.x,held.y,n)-held.rssi_dbm));
      }
      const mae=errors.reduce((a,b)=>a+b,0)/errors.length,score=mae+.04*Math.pow(n-2.5,2);
      if(!best||score<best.score-1e-12||(Math.abs(score-best.score)<1e-12&&Math.abs(n-2.5)<Math.abs(best.path_loss_exponent-2.5)))best={...calibrate(n),score:score,anchor_loo_mae_db:mae};
    }
    return best;
  }
  function idwValues(scene,x,y,values,power=2,obstacleAware=false) {let sum=0,weightSum=0;for(let i=0;i<scene.points.length;i++){const p=scene.points[i],d=Math.hypot(x-p.x,y-p.y);if(d<1e-12)return values[i];let w=1/Math.pow(Math.max(d,.05),power);if(obstacleAware){let loss=0;for(const o of [...scene.walls,...scene.furniture])if(segmentObjectHit([p.x,p.y],x,y,o))loss+=o.loss_db;w*=Math.exp(-.08*loss);}sum+=w*values[i];weightSum+=w;}return sum/weightSum;}
  function idwPredict(scene,x,y,power=2) {if(!scene.points.length)throw new Error('IDW 至少需要一个实测点');return idwValues(scene,x,y,scene.points.map(p=>p.rssi_dbm),power);}
  function betaPredictFixed(scene,x,y,exponent,power=2) {const params=betaParameters(scene,exponent),base=standardPredict(scene,x,y,params);const residuals=scene.points.map(p=>p.rssi_dbm-standardPredict(scene,p.x,p.y,params));return base+idwValues(scene,x,y,residuals,power,true);}
  function betaPredict(scene,x,y,power=2) {return betaPredictFixed(scene,x,y,betaParameters(scene).path_loss_exponent,power);}
  const DISTILL_FEATURES=['bias','idw_minus_beta_over_20','log_distance_over_2','attenuation_over_30','nearest_anchor_over_10','ap_distance_over_15','beta_plus_50_over_30','residual_times_distance'];
  function distillFeatures(scene,x,y) {const base=betaPredict(scene,x,y),raw=idwPredict(scene,x,y),r=(raw-base)/20,near=Math.min(nearestAnchor(scene,x,y),10)/10,d=Math.min(Math.hypot(x-scene.ap.x,y-scene.ap.y),15)/15;return[1,r,logDistanceAt(scene,x,y)/2,attenuationAt(scene,x,y)/30,near,d,(base+50)/30,r*Math.min(near*10/3,1)];}
  function distilledPredict(scene,x,y,model) {if(!model||model.schema!=='wifimap-distilled-residual-v1'||JSON.stringify(model.features)!==JSON.stringify(DISTILL_FEATURES))throw new Error('蒸馏学生模型缺失或特征版本不一致');const base=betaPredict(scene,x,y),f=distillFeatures(scene,x,y);let correction=20*f.reduce((sum,v,i)=>sum+v*Number(model.weights[i]),0);const cap=Number(model.max_correction_db||15);correction=clamp(correction,-cap,cap);return base+correction;}
  function clamp(v,a,b){return Math.max(a,Math.min(b,v));}
  function predict(scene,x,y,mode,model) {return mode==='standard'?standardPredict(scene,x,y,model):betaPredict(scene,x,y);}
  function gradeIndex(value) {let i=0;while(i<THRESHOLDS.length&&value>=THRESHOLDS[i])i++;return i;}
  function nearestAnchor(scene,x,y) {if(!scene.points.length)return Infinity;return Math.min(...scene.points.map(p=>Math.hypot(x-p.x,y-p.y)));}
  function predictGrid(project,mode,model,gridN=64,distilledModel=null) {
    const scene=normalizeScene(project,mode);if(gridN<16||gridN>160)throw new Error('gridN 必须在 16–160 之间');
    const w=scene.room.width_m,h=scene.room.depth_m,n=gridN,size=n*n,xs=new Float64Array(n),ys=new Float64Array(n);
    const values=new Float64Array(size),uncertainty=new Float64Array(size),nearest=new Float64Array(size);let mask=new Uint8Array(size),grades=new Uint8Array(size);
    for(let i=0;i<n;i++){xs[i]=(i+.5)/n*w;ys[i]=(i+.5)/n*h;}
    const params=mode==='beta'?betaParameters(scene):null;
    const residuals=params?scene.points.map(p=>p.rssi_dbm-standardPredict(scene,p.x,p.y,params)):null;
    for(let row=0;row<n;row++)for(let col=0;col<n;col++) {
      const k=row*n+col,x=xs[col],y=ys[row];if(!pointInPolygon(x,y,scene.room.outline)){values[k]=NaN;uncertainty[k]=NaN;nearest[k]=NaN;continue;}
      mask[k]=1;const base=standardPredict(scene,x,y,mode==='beta'?params:model);
      values[k]=mode==='beta'?(distilledModel?distilledPredict(scene,x,y,distilledModel):base+idwValues(scene,x,y,residuals,2,true)):base;grades[k]=gradeIndex(values[k])+1;
      nearest[k]=nearestAnchor(scene,x,y);
      if(mode==='beta'){const disagreement=Math.abs(values[k]-idwPredict(scene,x,y));uncertainty[k]=2+Math.min(nearest[k],5)*1.2+Math.min(disagreement,10)*.3;}
      else uncertainty[k]=8+Math.min(attenuationAt(scene,x,y),30)*.2;
    }
    return{nx:n,ny:n,xs:xs,ys:ys,rssi_dbm:values,grade:grades,inside_room:mask,uncertainty_db:uncertainty,nearest_anchor_m:nearest,scene:scene,beta_parameters:params};
  }
  const api={THRESHOLDS,GRADE_NAMES,GRADE_COLORS,FURNITURE,THIRD_PRIOR,normalizeScene,polygonArea,pointInPolygon,insideOrOn,segmentObjectHit,attenuationAt,logDistanceAt,standardPredict,betaParameters,betaPredict,idwPredict,distillFeatures,distilledPredict,predict,gradeIndex,predictGrid};
  root.RFMapNext=api;if(typeof module!=='undefined'&&module.exports)module.exports=api;
})(typeof window!=='undefined'?window:globalThis);
