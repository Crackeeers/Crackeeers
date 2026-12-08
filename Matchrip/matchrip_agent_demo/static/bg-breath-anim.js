// 背景呼吸动画 — 依赖 bg-breath-coords.js 中的 bgSvgPts
(function(){
  var cv=document.getElementById('bgBreathCanvas');
  if(!cv||typeof bgSvgPts==='undefined')return;
  var ctx=cv.getContext('2d');
  var W,H;
  function resize(){W=cv.width=window.innerWidth;H=cv.height=window.innerHeight;}
  resize();
  window.addEventListener('resize',resize);

  // 映射SVG viewBox(1600x1320)坐标到屏幕，匹配CSS: background-size:120% auto; background-position:center 52%
  function mc(sx,sy){
    var imgW=W*1.2;
    var imgH=imgW*(1320/1600);
    var ox=(W-imgW)/2;
    var oy=(H-imgH)*0.55;
    return{x:ox+sx*(imgW/1600),y:oy+sy*(imgH/1320)};
  }

  var allPts=[];
  for(var i=0;i<bgSvgPts.length;i++){
    allPts.push({
      sx:bgSvgPts[i][0],sy:bgSvgPts[i][1],
      phase:(i*2.39996+Math.floor(i/60)*1.618),
      freq:0.6+((i*7+Math.floor(i/60)*13)%17)/17*0.8
    });
  }

  function draw(){
    ctx.clearRect(0,0,W,H);
    var sec=Date.now()/1000;
    for(var i=0;i<allPts.length;i++){
      var p=allPts[i];
      var pos=mc(p.sx,p.sy);
      var flicker=0.1+0.9*Math.sin(sec*p.freq*Math.PI*2+p.phase);
      var rad=2.2+1.5*flicker;
      ctx.fillStyle='rgba(100,210,255,'+flicker.toFixed(2)+')';
      ctx.beginPath();ctx.arc(pos.x,pos.y,rad,0,Math.PI*2);ctx.fill();
      if(flicker>0.2){
        var pg=ctx.createRadialGradient(pos.x,pos.y,0,pos.x,pos.y,8+10*flicker);
        pg.addColorStop(0,'rgba(100,210,255,'+(flicker*0.7).toFixed(2)+')');
        pg.addColorStop(1,'transparent');
        ctx.fillStyle=pg;ctx.beginPath();ctx.arc(pos.x,pos.y,6+7*flicker,0,Math.PI*2);ctx.fill();
      }
    }
    requestAnimationFrame(draw);
  }
  requestAnimationFrame(draw);
})();
