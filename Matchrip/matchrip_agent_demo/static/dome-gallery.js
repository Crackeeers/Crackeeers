// Dome Gallery — 3D球面画廊（移植自 react-bits DomeGallery）
(function(){
  var COLS=20;
  var ROWS=7;
  var AUTO_SPEED=0.12;
  var MAX_VERT=15;
  var DRAG_SENS=15;
  var FRICTION=0.96;
  var RADIUS=420;

  var poiImages=[
    {src:'/static/poi-photos/南京中山陵.jpeg',alt:'南京中山陵'},
    {src:'/static/poi-photos/南京中山陵_2.jpeg',alt:'南京中山陵'},
    {src:'/static/poi-photos/南京夫子庙.jpeg',alt:'南京夫子庙'},
    {src:'/static/poi-photos/南京夫子庙_2.jpeg',alt:'南京夫子庙'},
    {src:'/static/poi-photos/南通濠河.jpeg',alt:'南通濠河'},
    {src:'/static/poi-photos/南通濠河_2.jpeg',alt:'南通濠河'},
    {src:'/static/poi-photos/宿迁洪泽湖湿地.jpeg',alt:'宿迁洪泽湖湿地'},
    {src:'/static/poi-photos/宿迁洪泽湖湿地_2.jpeg',alt:'宿迁洪泽湖湿地'},
    {src:'/static/poi-photos/常州市.jpeg',alt:'常州市'},
    {src:'/static/poi-photos/常州市_2.jpeg',alt:'常州市'},
    {src:'/static/poi-photos/常州春秋淹城.jpeg',alt:'常州春秋淹城'},
    {src:'/static/poi-photos/常州春秋淹城_2.jpeg',alt:'常州春秋淹城'},
    {src:'/static/poi-photos/常州溧阳天目湖.jpeg',alt:'常州溧阳天目湖'},
    {src:'/static/poi-photos/常州溧阳天目湖_2.jpeg',alt:'常州溧阳天目湖'},
    {src:'/static/poi-photos/徐州云龙湖.jpeg',alt:'徐州云龙湖'},
    {src:'/static/poi-photos/徐州云龙湖_2.jpeg',alt:'徐州云龙湖'},
    {src:'/static/poi-photos/扬州瘦西湖.jpeg',alt:'扬州瘦西湖'},
    {src:'/static/poi-photos/扬州瘦西湖_2.jpeg',alt:'扬州瘦西湖'},
    {src:'/static/poi-photos/无锡三国水浒城.jpeg',alt:'无锡三国水浒城'},
    {src:'/static/poi-photos/无锡三国水浒城_2.jpeg',alt:'无锡三国水浒城'},
    {src:'/static/poi-photos/无锡惠山古镇.jpeg',alt:'无锡惠山古镇'},
    {src:'/static/poi-photos/无锡惠山古镇_2.jpeg',alt:'无锡惠山古镇'},
    {src:'/static/poi-photos/无锡灵山大佛.jpeg',alt:'无锡灵山大佛'},
    {src:'/static/poi-photos/无锡灵山大佛_2.jpeg',alt:'无锡灵山大佛'},
    {src:'/static/poi-photos/无锡鼋头渚.jpeg',alt:'无锡鼋头渚'},
    {src:'/static/poi-photos/无锡鼋头渚_2.jpeg',alt:'无锡鼋头渚'},
    {src:'/static/poi-photos/泰州市溱湖湿地公园.jpeg',alt:'泰州市溱湖湿地公园'},
    {src:'/static/poi-photos/泰州溱湖湿地公园.jpeg',alt:'泰州溱湖湿地公园'},
    {src:'/static/poi-photos/淮安周恩来故里.jpeg',alt:'淮安周恩来故里'},
    {src:'/static/poi-photos/淮安周恩来故里_2.jpeg',alt:'淮安周恩来故里'},
    {src:'/static/poi-photos/盐城中华麋鹿园.jpeg',alt:'盐城中华麋鹿园'},
    {src:'/static/poi-photos/盐城中华麋鹿园_2.jpeg',alt:'盐城中华麋鹿园'},
    {src:'/static/poi-photos/苏州同里古镇.jpeg',alt:'苏州同里古镇'},
    {src:'/static/poi-photos/苏州同里古镇_2.jpeg',alt:'苏州同里古镇'},
    {src:'/static/poi-photos/苏州吴中太湖.jpeg',alt:'苏州吴中太湖'},
    {src:'/static/poi-photos/苏州吴中太湖_2.jpeg',alt:'苏州吴中太湖'},
    {src:'/static/poi-photos/苏州周庄古镇.jpeg',alt:'苏州周庄古镇'},
    {src:'/static/poi-photos/苏州周庄古镇_2.jpeg',alt:'苏州周庄古镇'},
    {src:'/static/poi-photos/苏州市金鸡湖.jpeg',alt:'苏州市金鸡湖'},
    {src:'/static/poi-photos/苏州沙家浜-虞山尚湖.jpeg',alt:'苏州沙家浜-虞山尚湖'},
    {src:'/static/poi-photos/苏州沙家浜-虞山尚湖_2.jpeg',alt:'苏州沙家浜-虞山尚湖'},
    {src:'/static/poi-photos/苏州留园.jpeg',alt:'苏州留园'},
    {src:'/static/poi-photos/苏州虎丘山.jpeg',alt:'苏州虎丘山'},
    {src:'/static/poi-photos/苏州金鸡湖.jpeg',alt:'苏州金鸡湖'},
    {src:'/static/poi-photos/连云港花果山.jpeg',alt:'连云港花果山'},
    {src:'/static/poi-photos/连云港花果山_2.jpeg',alt:'连云港花果山'},
    {src:'/static/poi-photos/连云港连岛景区.jpeg',alt:'连云港连岛景区'},
    {src:'/static/poi-photos/连云港连岛景区.png',alt:'连云港连岛景区'},
    {src:'/static/poi-photos/镇江句容茅山.jpeg',alt:'镇江句容茅山'},
    {src:'/static/poi-photos/镇江句容茅山.png',alt:'镇江句容茅山'},
    {src:'/static/poi-photos/镇江金山焦山北固山.jpeg',alt:'镇江金山焦山北固山'},
    {src:'/static/poi-photos/镇江金山焦山北固山_2.jpeg',alt:'镇江金山焦山北固山'}
  ];

  function clamp(v,min,max){return Math.min(Math.max(v,min),max)}

  var built=false;

  function build(){
    var container=document.getElementById('domeGallery');
    if(!container||built) return;
    built=true;

    // 简化结构：container > sphere（直接用perspective在container上）
    var sphere=document.createElement('div');
    sphere.className='dome-sphere';
    sphere.style.cssText='position:absolute;left:50%;top:50%;width:0;height:0;transform-style:preserve-3d;';

    var tiles=[];
    var idx=0;
    for(var row=0;row<ROWS;row++){
      var phi=((row+1)/(ROWS+1))*Math.PI;
      var xAngle=90-phi*180/Math.PI;
      var rowR=Math.sin(phi);
      var colsInRow=Math.max(4,Math.round(COLS*rowR));
      for(var col=0;col<colsInRow;col++){
        var yAngle=col*(360/colsInRow)+(row%2===0?0:360/colsInRow/2);
        var img=poiImages[idx%poiImages.length];
        idx++;

        var tile=document.createElement('div');
        tile.className='dome-tile';
        tile.style.transform='rotateY('+yAngle+'deg) rotateX('+xAngle+'deg) translateZ('+RADIUS+'px)';

        var inner=document.createElement('div');
        inner.className='dome-tile-img';
        var imgEl=document.createElement('img');
        imgEl.src=img.src;imgEl.alt=img.alt;imgEl.loading='lazy';
        var label=document.createElement('div');
        label.className='dome-label';
        label.textContent=img.alt;

        inner.appendChild(imgEl);
        inner.appendChild(label);
        tile.appendChild(inner);
        sphere.appendChild(tile);
        tiles.push({el:tile,ry:yAngle,rx:xAngle});
      }
    }

    // 包裹层：用于perspective + overflow clip
    var wrapper=document.createElement('div');
    wrapper.style.cssText='position:absolute;inset:0;overflow:hidden;touch-action:none;user-select:none;cursor:grab;';
    wrapper.onmousedown=function(){wrapper.style.cursor='grabbing';};
    wrapper.onmouseup=function(){wrapper.style.cursor='grab';};

    // perspective容器（不能和overflow:hidden在同一个元素）
    var persp=document.createElement('div');
    persp.style.cssText='position:absolute;inset:0;perspective:1000px;perspective-origin:50% 50%;';

    persp.appendChild(sphere);
    wrapper.appendChild(persp);

    // 叠加层
    var overlay=document.createElement('div');overlay.className='dome-overlay';
    var edgeT=document.createElement('div');edgeT.className='dome-edge dome-edge-top';
    var edgeB=document.createElement('div');edgeB.className='dome-edge dome-edge-bottom';
    var hint=document.createElement('div');hint.className='dome-hint';
    hint.textContent='拖拽旋转 · 探索江苏景点';

    container.appendChild(wrapper);
    container.appendChild(overlay);
    container.appendChild(edgeT);
    container.appendChild(edgeB);
    container.appendChild(hint);

    // 旋转状态
    var rot={x:0,y:0};
    var vel={x:0,y:0};
    var dragging=false;
    var startPos=null;
    var startRot=null;
    var autoRotate=true;
    var lastMouse={x:0,y:0};
    var idleTimer=null;

    function apply(){
      sphere.style.transform='rotateX('+rot.x+'deg) rotateY('+rot.y+'deg)';
    }

    function tick(){
      if(!dragging){
        if(autoRotate){
          rot.y+=AUTO_SPEED;
        }else{
          rot.y+=vel.x;
          rot.x+=vel.y;
          rot.x=clamp(rot.x,-MAX_VERT,MAX_VERT);
          vel.x*=FRICTION;
          vel.y*=FRICTION;
          if(Math.abs(vel.x)<0.005&&Math.abs(vel.y)<0.005){
            vel.x=0;vel.y=0;
          }
        }
        apply();
      }
      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
    apply();

    function onDown(e){
      e.preventDefault();
      dragging=true;autoRotate=false;
      container.classList.add('interacted');
      if(idleTimer) clearTimeout(idleTimer);
      var cx=e.touches?e.touches[0].clientX:e.clientX;
      var cy=e.touches?e.touches[0].clientY:e.clientY;
      startPos={x:cx,y:cy};
      startRot={x:rot.x,y:rot.y};
      lastMouse={x:cx,y:cy};
      vel={x:0,y:0};
    }
    function onMove(e){
      if(!dragging||!startPos) return;
      var cx=e.touches?e.touches[0].clientX:e.clientX;
      var cy=e.touches?e.touches[0].clientY:e.clientY;
      rot.y=startRot.y+(cx-startPos.x)/DRAG_SENS;
      rot.x=clamp(startRot.x-(cy-startPos.y)/DRAG_SENS,-MAX_VERT,MAX_VERT);
      vel.x=(cx-lastMouse.x)/DRAG_SENS*0.4;
      vel.y=-(cy-lastMouse.y)/DRAG_SENS*0.4;
      lastMouse={x:cx,y:cy};
      apply();
    }
    function onUp(){
      dragging=false;startPos=null;
      wrapper.style.cursor='grab';
      idleTimer=setTimeout(function(){autoRotate=true;},5000);
    }

    wrapper.addEventListener('mousedown',onDown);
    wrapper.addEventListener('touchstart',onDown,{passive:false});
    window.addEventListener('mousemove',onMove);
    window.addEventListener('touchmove',onMove,{passive:true});
    window.addEventListener('mouseup',onUp);
    window.addEventListener('touchend',onUp);
  }

  // 延迟初始化：等探索页面可见
  function tryBuild(){
    var c=document.getElementById('domeGallery');
    if(!c) return;
    if(c.offsetHeight>0){build();return;}
    // 监听可见性变化
    var obs=new MutationObserver(function(){
      if(c.offsetHeight>0){obs.disconnect();build();}
    });
    obs.observe(document.body,{attributes:true,subtree:true,attributeFilter:['style','class']});
    document.addEventListener('click',function fn(){
      setTimeout(function(){if(c.offsetHeight>0){document.removeEventListener('click',fn);build();}},300);
    });
  }

  if(document.readyState==='loading'){
    document.addEventListener('DOMContentLoaded',tryBuild);
  }else{
    setTimeout(tryBuild,200);
  }
})();
