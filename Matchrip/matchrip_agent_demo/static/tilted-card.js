// Tilted Card — vanilla JS 3D倾斜效果（移植自 react-bits）
(function(){
  var AMPLITUDE=14,SCALE_HOVER=1.05;
  var SPRING={damping:.15,stiffness:.08};

  function springLerp(current,target,velocity,dt){
    var force=(target-current)*SPRING.stiffness;
    velocity+=force;
    velocity*=(1-SPRING.damping);
    current+=velocity*dt;
    return{value:current,velocity:velocity};
  }

  function initTiltedCard(figure){
    var inner=figure.querySelector('.tilted-card-inner');
    var caption=figure.querySelector('.tilted-card-caption');
    if(!inner)return;

    var state={
      rotX:0,rotY:0,scale:1,
      targetRotX:0,targetRotY:0,targetScale:1,
      vRotX:0,vRotY:0,vScale:0,
      capX:0,capY:0,capOpacity:0,
      running:false
    };

    function tick(){
      var dt=1;
      var rx=springLerp(state.rotX,state.targetRotX,state.vRotX,dt);
      var ry=springLerp(state.rotY,state.targetRotY,state.vRotY,dt);
      var sc=springLerp(state.scale,state.targetScale,state.vScale,dt);
      state.rotX=rx.value;state.vRotX=rx.velocity;
      state.rotY=ry.value;state.vRotY=ry.velocity;
      state.scale=sc.value;state.vScale=sc.velocity;

      inner.style.transform='rotateX('+state.rotX.toFixed(2)+'deg) rotateY('+state.rotY.toFixed(2)+'deg) scale('+state.scale.toFixed(4)+')';

      if(caption){
        caption.style.transform='translate('+state.capX+'px,'+state.capY+'px)';
        caption.style.opacity=state.capOpacity;
      }

      var moving=Math.abs(state.rotX-state.targetRotX)>0.01||
                 Math.abs(state.rotY-state.targetRotY)>0.01||
                 Math.abs(state.scale-state.targetScale)>0.001;
      if(moving){
        requestAnimationFrame(tick);
      }else{
        state.running=false;
      }
    }

    function startAnim(){
      if(!state.running){state.running=true;requestAnimationFrame(tick);}
    }

    figure.addEventListener('mousemove',function(e){
      var rect=figure.getBoundingClientRect();
      var ox=e.clientX-rect.left-rect.width/2;
      var oy=e.clientY-rect.top-rect.height/2;
      state.targetRotX=(oy/(rect.height/2))*-AMPLITUDE;
      state.targetRotY=(ox/(rect.width/2))*AMPLITUDE;
      if(caption){
        state.capX=e.clientX-rect.left;
        state.capY=e.clientY-rect.top;
      }
      startAnim();
    });

    figure.addEventListener('mouseenter',function(){
      state.targetScale=SCALE_HOVER;
      if(caption)state.capOpacity=1;
      startAnim();
    });

    figure.addEventListener('mouseleave',function(){
      state.targetRotX=0;state.targetRotY=0;state.targetScale=1;
      if(caption)state.capOpacity=0;
      startAnim();
    });
  }

  function init(){
    var cards=document.querySelectorAll('.tilted-card-figure');
    for(var i=0;i<cards.length;i++) initTiltedCard(cards[i]);
  }

  if(document.readyState==='loading'){
    document.addEventListener('DOMContentLoaded',init);
  }else{
    init();
  }
})();
