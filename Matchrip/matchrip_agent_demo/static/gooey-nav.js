// Gooey Nav — 粒子爆炸导航（移植自 react-bits，适配 Alpine.js）
(function(){
  var ANIM_TIME=200,PARTICLE_COUNT=12;
  var PARTICLE_DIST=[70,8],PARTICLE_R=80,TIME_VARIANCE=80;
  var COLORS=[1,2,3,1,2,3,1,4];

  function noise(n){n=n||1;return n/2-Math.random()*n;}
  function getXY(distance,pointIndex,totalPoints){
    var angle=((360+noise(8))/totalPoints)*pointIndex*(Math.PI/180);
    return[distance*Math.cos(angle),distance*Math.sin(angle)];
  }
  function createParticle(i,t,d,r){
    var rotate=noise(r/10);
    return{
      start:getXY(d[0],PARTICLE_COUNT-i,PARTICLE_COUNT),
      end:getXY(d[1]+noise(7),PARTICLE_COUNT-i,PARTICLE_COUNT),
      time:t,scale:1+noise(0.2),
      color:COLORS[Math.floor(Math.random()*COLORS.length)],
      rotate:rotate>0?(rotate+r/20)*10:(rotate-r/20)*10
    };
  }

  function makeParticles(element){
    var bubbleTime=ANIM_TIME*2+TIME_VARIANCE;
    element.style.setProperty('--time',bubbleTime+'ms');
    for(var i=0;i<PARTICLE_COUNT;i++){
      var t=ANIM_TIME*2+noise(TIME_VARIANCE*2);
      var p=createParticle(i,t,PARTICLE_DIST,PARTICLE_R);
      element.classList.remove('active');
      (function(el,pp,tt){
        setTimeout(function(){
          var particle=document.createElement('span');
          var point=document.createElement('span');
          particle.classList.add('particle');
          particle.style.setProperty('--start-x',pp.start[0]+'px');
          particle.style.setProperty('--start-y',pp.start[1]+'px');
          particle.style.setProperty('--end-x',pp.end[0]+'px');
          particle.style.setProperty('--end-y',pp.end[1]+'px');
          particle.style.setProperty('--time',pp.time+'ms');
          particle.style.setProperty('--scale',''+pp.scale);
          particle.style.setProperty('--color','var(--color-'+pp.color+',white)');
          particle.style.setProperty('--rotate',pp.rotate+'deg');
          point.classList.add('point');
          particle.appendChild(point);
          el.appendChild(particle);
          requestAnimationFrame(function(){el.classList.add('active');});
          setTimeout(function(){try{el.removeChild(particle);}catch(e){}},tt);
        },0);
      })(element,p,t);
    }
  }

  var pages=[
    {key:'home',label:'首页'},
    {key:'survey',label:'偏好'},
    {key:'chat',label:'推荐'},
    {key:'explain',label:'解读'},
    {key:'explore',label:'探索'}
  ];

  function initGooeyNav(){
    var mastNav=document.querySelector('.mast-nav');
    if(!mastNav)return;

    // Wrap existing nav in gooey container
    var container=document.createElement('div');
    container.className='gooey-nav-container';
    mastNav.parentNode.insertBefore(container,mastNav);

    // Build new nav UL
    var nav=document.createElement('nav');
    var ul=document.createElement('ul');

    var filterSpan=document.createElement('span');
    filterSpan.className='effect filter';
    var textSpan=document.createElement('span');
    textSpan.className='effect text';

    var activeIndex=0;
    var lis=[];

    function updateEffectPosition(el){
      if(!el)return;
      var containerRect=container.getBoundingClientRect();
      var pos=el.getBoundingClientRect();
      var styles={
        left:(pos.x-containerRect.x)+'px',
        top:(pos.y-containerRect.y)+'px',
        width:pos.width+'px',
        height:pos.height+'px'
      };
      Object.assign(filterSpan.style,styles);
      Object.assign(textSpan.style,styles);
      textSpan.innerText=el.innerText;
    }

    function setAlpinePage(key){
      var appEl=document.querySelector('[x-data]');
      if(appEl&&appEl._x_dataStack&&appEl._x_dataStack[0]){
        appEl._x_dataStack[0].page=key;
      }
    }

    function handleClick(index,liEl){
      if(activeIndex===index)return;
      for(var j=0;j<lis.length;j++){
        lis[j].classList.toggle('active',j===index);
      }
      activeIndex=index;
      updateEffectPosition(liEl);

      var particles=filterSpan.querySelectorAll('.particle');
      for(var k=particles.length-1;k>=0;k--){
        filterSpan.removeChild(particles[k]);
      }
      textSpan.classList.remove('active');
      void textSpan.offsetWidth;
      textSpan.classList.add('active');
      makeParticles(filterSpan);

      setAlpinePage(pages[index].key);
    }

    for(var i=0;i<pages.length;i++){
      var li=document.createElement('li');
      if(i===0)li.classList.add('active');
      var a=document.createElement('a');
      a.href='javascript:void(0)';
      a.textContent=pages[i].label;
      li.appendChild(a);
      (function(idx,liEl){
        liEl.addEventListener('click',function(e){
          e.preventDefault();
          handleClick(idx,liEl);
        });
      })(i,li);
      lis.push(li);
      ul.appendChild(li);
    }

    nav.appendChild(ul);
    container.appendChild(nav);
    container.appendChild(filterSpan);
    container.appendChild(textSpan);

    // Remove original Alpine nav
    mastNav.style.display='none';

    // Set initial position
    requestAnimationFrame(function(){
      setTimeout(function(){
        updateEffectPosition(lis[0]);
        textSpan.classList.add('active');
      },150);
    });

    // Sync: when Alpine page changes externally (e.g. from buttons in page content)
    window._gooeyNavSync=function(pageKey){
      for(var m=0;m<pages.length;m++){
        if(pages[m].key===pageKey&&m!==activeIndex){
          for(var n=0;n<lis.length;n++){
            lis[n].classList.toggle('active',n===m);
          }
          activeIndex=m;
          updateEffectPosition(lis[m]);
          textSpan.classList.remove('active');
          void textSpan.offsetWidth;
          textSpan.classList.add('active');
          makeParticles(filterSpan);
          break;
        }
      }
    };

    window.addEventListener('resize',function(){
      updateEffectPosition(lis[activeIndex]);
    });
  }

  // Wait for Alpine to be ready
  document.addEventListener('alpine:init',function(){
    setTimeout(initGooeyNav,50);
  });
  // Fallback if alpine:init already fired
  if(window.Alpine&&window.Alpine.version){
    setTimeout(initGooeyNav,100);
  }
})();
