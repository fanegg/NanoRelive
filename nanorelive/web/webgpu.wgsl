struct Lens {
 eye:vec4f, x:vec4f, y:vec4f, z:vec4f, delta:vec4f,
 lens:vec4f, size:vec4f, counts:vec4u
}
@group(0) @binding(0) var<uniform> L:Lens;
@group(0) @binding(1) var<storage,read> xyz:array<vec4f>;
@group(0) @binding(2) var<storage,read> code:array<u32>;
@group(0) @binding(3) var<storage,read> order:array<u32>;
struct Splat {
 @builtin(position) clip:vec4f,
 @location(0) @interpolate(flat) centre:vec2f,
 @location(1) @interpolate(flat) cone:vec3f,
 @location(2) @interpolate(flat) rgb:vec4f,
}
fn linear(c:vec3f)->vec3f{
 return select(pow((c+.055)/1.055,vec3f(2.4)),c/12.92,c<=vec3f(.04045));
}
@vertex fn point(@builtin(vertex_index) vi:u32,@builtin(instance_index) i:u32)->Splat {
 let id=order[i];
 let p=xyz[id];
 let word=code[id];
 let kind=word>>30u;
 let v=p.xyz+select(vec3f(0),L.delta.xyz,kind==2u)-L.eye.xyz;
 let q=vec3f(dot(v,L.x.xyz),dot(v,L.y.xyz),dot(v,L.z.xyz));
 let iz=1./max(q.z,.01);
 let screen=L.size.xy;
 let centre=L.lens.xy*q.xy*iz+L.lens.zw;
 let u=clamp(q.xy*iz,-(L.lens.zw+.15*screen)/L.lens.xy,(1.15*screen-L.lens.zw)/L.lens.xy);
 let sy=1.008+f32((word>>24u)&63u)*.0000625;
 let s=p.w*vec3f(1,sy,sqrt(sy));
 let jx=(L.x.xyz-L.z.xyz*u.x)*s*(L.lens.x*iz);
 let jy=(L.y.xyz-L.z.xyz*u.y)*s*(L.lens.y*iz);
 let xx=dot(jx,jx);
 let xy=dot(jx,jy);
 let yy=dot(jy,jy);
 let det=xx*yy-xy*xy;
 let radius=3.12*sqrt(vec2f(xx,yy));
 let corner=vec2f(f32(vi&1u),f32(vi>>1u))*2.-1.;
 let dst=centre+corner*radius;
 let clip=vec4f(vec2f(2.,-2.)*(dst/screen-vec2f(.5)),0.,1.);
 var o:Splat;
 o.clip=select(vec4f(3.,3.,3.,1.),clip,q.z>.01&&det>1.e-12);
 o.centre=centre;
 o.cone=vec3f(yy,-xy,xx)/max(1.e-12,det);
 o.rgb=vec4f(linear(unpack4x8unorm(word).xyz),select(.5,L.size.z,kind==0u));
 return o;
}
struct Result {
 @location(0) colour:vec4f,
}
@fragment fn colour(in:Splat)->Result{
 let p=in.centre-in.clip.xy;
 let s=.5*(in.cone.x*p.x*p.x+in.cone.z*p.y*p.y)+in.cone.y*p.x*p.y;
 let a=in.rgb.a*exp(-s);
 if(s<0.||a<1./255.){discard;}
 var o:Result;
 o.colour=vec4f(in.rgb.xyz*a,a);
 return o;
}
@group(0) @binding(4) var acc:texture_2d<f32>;
fn srgb(v:vec3f)->vec3f{
 let x=clamp(v,vec3f(0.),vec3f(1.));
 return select(1.055*pow(x,vec3f(1./2.4))-.055,x*12.92,x<=vec3f(.0031308));
}
@vertex fn fullscreen(@builtin(vertex_index) id:u32)->@builtin(position) vec4f{
 return vec4f(vec2f(f32((id<<1u)&2u),f32(id&2u))*2.-1.,0.,1.);
}
@fragment fn show(@builtin(position) coord:vec4f)->@location(0) vec4f{
 let p=vec2i(coord.xy);
 let a=textureLoad(acc,p,0);
 return vec4f(srgb(a.rgb),1.);
}
