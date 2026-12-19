// MMP_SatCUDA.cu's separating axis tests of two convex hulls (TestSepAxis, findSeparatingAxis,
// findSeparatingAxisEdgeEdge), for findSeparatingAxisVertexFaceKernelImpl and findSeparatingAxisEdgeEdgeKernelImpl.
// They read the hulls' faces, vertices and unique edges from the bindings faces, vertices, uniqueEdges; CUDA's
// pointer arguments sep and dmin are function pointers here.

fn testSepAxis(hullA: ConvexPolyhedron, hullB: ConvexPolyhedron, posA: vec4<f32>, ornA: vec4<f32>, posB: vec4<f32>,
               ornB: vec4<f32>, sepAxis: vec4<f32>, depth: ptr<function, f32>, margin: f32) -> bool {
  let p0 = project(hullA, posA, ornA, sepAxis);
  let p1 = project(hullB, posB, ornB, sepAxis);
  if (projectionsApart(p0.mn, p0.mx, p1.mn, p1.mx, margin)) {
    return false;
  }
  let d0 = p0.mx - p1.mn;
  let d1 = p1.mx - p0.mn;
  *depth = select(d1, d0, d0 < d1);
  return true;
}

// hullA's face normals
fn findSeparatingAxis(hullA: ConvexPolyhedron, hullB: ConvexPolyhedron, posA1: vec4<f32>, ornA: vec4<f32>,
                      posB1: vec4<f32>, ornB: vec4<f32>, deltaC2: vec4<f32>, sep: ptr<function, vec4<f32>>,
                      dmin: ptr<function, f32>, margin: f32) -> bool {
  var posA = posA1;
  posA.w = 0.0;
  var posB = posB1;
  posB.w = 0.0;
  let numFacesA = hullA.numFaces;
  for (var i = 0; i < numFacesA; i++) {
    let normal = faces[hullA.faceOffset + i].plane;
    var faceANormalWS = quatRotatec(ornA, normal);
    if (dot3c(deltaC2, faceANormalWS) < 0.0) {
      faceANormalWS = faceANormalWS * -1.0;
    }
    var d: f32;
    if (!testSepAxis(hullA, hullB, posA, ornA, posB, ornB, faceANormalWS, &d, margin)) {
      return false;
    }
    if (d < *dmin) {
      *dmin = d;
      *sep = faceANormalWS;
    }
  }
  if (dot3c(-deltaC2, *sep) > 0.0) {
    *sep = -(*sep);
  }
  return true;
}

// the cross products of the hulls' unique edges
fn findSeparatingAxisEdgeEdge(hullA: ConvexPolyhedron, hullB: ConvexPolyhedron, posA1: vec4<f32>, ornA: vec4<f32>,
                              posB1: vec4<f32>, ornB: vec4<f32>, deltaC2: vec4<f32>, sep: ptr<function, vec4<f32>>,
                              dmin: ptr<function, f32>, margin: f32) -> bool {
  var posA = posA1;
  posA.w = 0.0;
  var posB = posB1;
  posB.w = 0.0;
  for (var e0 = 0; e0 < hullA.numUniqueEdges; e0++) {
    let edge0 = uniqueEdges[hullA.uniqueEdgesOffset + e0];
    let edge0World = quatRotatec(ornA, edge0);
    for (var e1 = 0; e1 < hullB.numUniqueEdges; e1++) {
      let edge1 = uniqueEdges[hullB.uniqueEdgesOffset + e1];
      let edge1World = quatRotatec(ornB, edge1);
      var crossje = cross3c(edge0World, edge1World);
      if (!isAlmostZero(crossje)) {
        crossje = normalize3c(crossje);
        if (dot3c(deltaC2, crossje) < 0.0) {
          crossje = crossje * -1.0;
        }
        let p0 = project(hullA, posA, ornA, crossje);
        let p1 = project(hullB, posB, ornB, crossje);
        if (projectionsApart(p0.mn, p0.mx, p1.mn, p1.mx, margin)) {
          return false;
        }
        let d0 = p0.mx - p1.mn;
        let d1 = p1.mx - p0.mn;
        let dist = select(d1, d0, d0 < d1);
        if (dist < *dmin) {
          *dmin = dist;
          *sep = crossje;
        }
      }
    }
  }
  if (dot3c(-deltaC2, *sep) > 0.0) {
    *sep = -(*sep);
  }
  return true;
}
