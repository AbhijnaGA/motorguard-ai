export const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api/v1';
export async function getJSON<T=any>(path:string):Promise<T>{const r=await fetch(API+path); if(!r.ok) throw new Error(`${r.status} ${r.statusText}: ${await r.text()}`); return r.json();}
export async function postJSON<T=any>(path:string, body:any={}):Promise<T>{const r=await fetch(API+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}); if(!r.ok) throw new Error(`${r.status} ${r.statusText}: ${await r.text()}`); return r.json();}
export function exportCSV(){window.open(API+'/dataset/export','_blank');}
