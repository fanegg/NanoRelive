export function viewOf(row,sample,meta) {
  const [x,y,z,yaw,pitch]=sample;
  const ref=sample[8]?meta.frames[sample[8]-1]:row;
  const p=ref.pose,k=ref.k;
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
  const rotate=([x,y,z])=>p.slice(0,3).map(r=>r[0]*x+r[1]*y+r[2]*z);
  const axes=[[cy,0,-sy],[sy*sp,cp,cy*sp],[sy*cp,-sp,cy*cp]].map(rotate);
  const eye=rotate([x,y,z]).map((v,i)=>v+p[i][3]);
  const delta=sample.slice(5,8).map((v,i)=>v+row.edit[i]);
  return {eye,axes,delta,lens:[k[0][0],k[1][1],k[0][2],k[1][2]]};
}
