import os
from OpenGL.GL import *
 
class OBJ:
    def __init__(self, filename, swapyz=False):
        """Loads a Wavefront OBJ file with improved error handling and triangulation."""
        self.vertices = []
        self.normals = []
        self.texcoords = []
        self.faces = []
        material = None
        dir = os.path.dirname(filename)

        with open(filename, "r") as file:
            for line in file:
                if line.startswith('#') or not line.strip():
                    continue
                
                values = line.split()
                if not values:
                    continue

                if values[0] == 'v':  # Vertex
                    v = list(map(float, values[1:4]))
                    if swapyz:
                        v = (v[0], v[2], v[1])
                    self.vertices.append(v)

                elif values[0] == 'vn':  # Vertex Normal
                    v = list(map(float, values[1:4]))
                    if swapyz:
                        v = (v[0], v[2], v[1])
                    self.normals.append(v)

                elif values[0] == 'vt':  # Texture Coordinate
                    self.texcoords.append(list(map(float, values[1:3])))

                elif values[0] in ('usemtl', 'usemat'):  # Material
                    material = values[1]

                elif values[0] == 'f':  # Face
                    face = []
                    norms = []
                    texcoords = []

                    for v in values[1:]:
                        w = v.split('/')
                        face.append(int(w[0]) - 1)  # Convert 1-based to 0-based index
                        
                        texcoords.append(int(w[1]) - 1 if len(w) > 1 and w[1] else None)
                        norms.append(int(w[2]) - 1 if len(w) > 2 and w[2] else None)

                    # Triangulate if necessary
                    if len(face) > 3:
                        for i in range(1, len(face) - 1):
                            self.faces.append((
                                [face[0], face[i], face[i + 1]],
                                [norms[0], norms[i], norms[i + 1]],
                                [texcoords[0], texcoords[i], texcoords[i + 1]],
                                material
                            ))
                    else:
                        self.faces.append((face, norms, texcoords, material))

        # Debugging information
        print(f"Loaded OBJ: {filename}")
        print(f"Vertices: {len(self.vertices)}, Normals: {len(self.normals)}, Texcoords: {len(self.texcoords)}, Faces: {len(self.faces)}")

    def render(self):
        glBegin(GL_TRIANGLES)
        for face in self.faces:
            vertices, normals, texture_coords, material = face
            for i in range(len(vertices)):
                if normals[i] is not None:
                    glNormal3fv(self.normals[normals[i]])
                if texture_coords[i] is not None and len(self.texcoords) > 0:
                    glTexCoord2fv(self.texcoords[texture_coords[i]])
                glVertex3fv(self.vertices[vertices[i]])
        glEnd()
