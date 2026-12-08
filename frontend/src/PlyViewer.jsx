// Fitted Anny avatar (avatar.ply from stage 6), z-up in metres, floor at z = 0. Display only.
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";

export default function PlyViewer({ url, height = 460 }) {
  const host = useRef(null);
  const [msg, setMsg] = useState("Loading avatar…");

  useEffect(() => {
    const el = host.current;
    if (!el) return undefined;
    const w = el.clientWidth || 400;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(w, height);
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(30, w / height, 0.05, 50);
    camera.up.set(0, 0, 1);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.4);
    sun.position.set(2, -3, 4);
    scene.add(sun);
    const grid = new THREE.GridHelper(2, 8, 0x9aa3ad, 0xc9ced6);
    grid.rotation.x = Math.PI / 2;
    scene.add(grid);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    let alive = true;
    new PLYLoader().load(
      url,
      (geo) => {
        if (!alive) return;
        geo.computeVertexNormals();
        const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0xb9c3d1, roughness: 0.75 }));
        scene.add(mesh);
        geo.computeBoundingBox();
        const b = geo.boundingBox;
        const c = new THREE.Vector3();
        b.getCenter(c);
        const h = b.max.z - b.min.z || 1.7;
        controls.target.copy(c);
        camera.position.set(c.x, c.y - h * 2.6, c.z + h * 0.1); // front view (-y)
        controls.update();
        setMsg("");
      },
      undefined,
      () => alive && setMsg("Avatar could not be loaded."),
    );

    let raf = 0;
    const tick = () => {
      controls.update();
      renderer.render(scene, camera);
      raf = requestAnimationFrame(tick);
    };
    tick();
    const onResize = () => {
      const nw = el.clientWidth || w;
      renderer.setSize(nw, height);
      camera.aspect = nw / height;
      camera.updateProjectionMatrix();
    };
    window.addEventListener("resize", onResize);
    return () => {
      alive = false;
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", onResize);
      controls.dispose();
      renderer.dispose();
      scene.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); });
      el.removeChild(renderer.domElement);
    };
  }, [url, height]);

  return (
    <div className="viewer" style={{ height }}>
      <div ref={host} className="viewer-canvas" />
      {msg && <div className="viewer-msg">{msg}</div>}
      <div className="viewer-hint">drag to turn · scroll to zoom</div>
    </div>
  );
}
