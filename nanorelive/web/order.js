// Depth counting sort with a three-level parallel prefix.
export const orderShader=`
struct Lens {
 eye:vec4f, x:vec4f, y:vec4f, z:vec4f, delta:vec4f,
 lens:vec4f, size:vec4f, counts:vec4u
}
@group(0) @binding(0) var<uniform> L:Lens;
@group(0) @binding(1) var<storage,read> xyz:array<vec4f>;
@group(0) @binding(2) var<storage,read> code:array<u32>;
@group(0) @binding(3) var<storage,read_write> order:array<u32>;
@group(0) @binding(4) var<storage,read_write> count:array<atomic<u32>>;
@group(0) @binding(5) var<storage,read_write> keys:array<u32>;
@group(0) @binding(6) var<storage,read_write> group:array<u32>;
@group(0) @binding(7) var<storage,read_write> blocks:array<u32>;
@compute @workgroup_size(256) fn histogram(@builtin(global_invocation_id) gid:vec3u) {
 let id=gid.x;
 if(id>=L.counts.x){return;}
 let j=select(id,id+L.counts.z,id>=L.counts.w);
 let pt=xyz[j].xyz+select(vec3f(0.),L.delta.xyz,(code[j]>>30u)==2u);
 let rank=u32(clamp((dot(pt,L.z.xyz)+1.75)*(f32(L.counts.y)/5.5),0.,f32(L.counts.y-1u)));
 keys[id]=rank;
 atomicAdd(&count[rank],1u);
}
var<workgroup> sums:array<u32,256>;
fn integrate(val:u32,i:u32)->u32{
 sums[i]=val;
 for(var s=1u;s<256u;s=s<<1u){
   workgroupBarrier();
   let left=select(0u,sums[(i-s)&255u],i>=s);
   workgroupBarrier();
   sums[i]+=left;
 }
 workgroupBarrier();
 return sums[i]-val;
}
@compute @workgroup_size(256) fn chunk(@builtin(global_invocation_id) gid:vec3u,@builtin(local_invocation_index) j:u32){
 let i=gid.x;
 let val=atomicLoad(&count[i]);
 let v=integrate(val,j);
 atomicStore(&count[i],v);
 if(j==255u){group[i>>8u]=v+val;}
}
@compute @workgroup_size(256) fn page(@builtin(global_invocation_id) gid:vec3u,@builtin(local_invocation_index) j:u32){
 let i=gid.x;
 let val=group[i];
 let v=integrate(val,j);
 group[i]=v;
 if(j==255u){blocks[i>>8u]=v+val;}
}
@compute @workgroup_size(256) fn root(@builtin(local_invocation_index) j:u32){
 let val=blocks[j];
 let v=integrate(val,j);
 blocks[j]=v;
}
@compute @workgroup_size(256) fn scatter(@builtin(global_invocation_id) gid:vec3u){
 let i=gid.x;
 if(i>=L.counts.x){return;}
 let k=keys[i];
 let p=atomicAdd(&count[k],1u)+group[k>>8u]+blocks[k>>16u];
 order[L.counts.x-p-1u]=select(i,i+L.counts.z,i>=L.counts.w);
}`;
