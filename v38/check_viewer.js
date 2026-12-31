// Dependency-free smoke test of all report controls with small image placeholders.
const fs=require('fs')
const html=fs.readFileSync('V3.8-遗忘与迁移对照.html','utf8')
const data=JSON.parse(html.split('id="data" type="application/json">')[1].split('</script>')[0])
for(const key in data.photos)data.photos[key]='png'
const dom={data:{textContent:JSON.stringify(data)}}
const document={getElementById:k=>dom[k]??={value:'',disabled:false}}
const script=html.split('<script>')[1].split('</script>')[0]
const exercise=`
let panels=0
for(const mode of ['offline','prevention']){
 phase(mode)
 if(/undefined|NaN/.test($('compare').innerHTML))throw Error(mode)
}
for(const k of ['files','contacts','regression']){
 $('group').value=k
 group()
 for(const z of (k==='regression'?[38]:[37,38,39]))for(let i=0;i<selected.length;i++){
   $('seed').value=z;$('task').value=i;loadCase()
   for(step=0;step<=last;step++){
     render()
     if(/undefined|NaN/.test($('panels').innerHTML+$('info').textContent))throw Error([k,z,i,step])
     panels+=current.length
   }
 }
}
console.log('Verified all 35 trial selectors and',panels,'policy panels')
`
require('vm').runInNewContext(script+';'+exercise,{document,console},{timeout:15000})
