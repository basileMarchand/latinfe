"""Export volume-weighted cell averages of the archived Gauss fields to ParaView."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

def array(parent,name,a,kind='Float64',ncomp=None):
    a=np.asarray(a)
    k=dict(type=kind,format='ascii')
    if name:k['Name']=name
    if ncomp:k['NumberOfComponents']=str(ncomp)
    d=ET.SubElement(parent,'DataArray',k)
    fmt='{:.16g}' if kind=='Float64' else '{:d}'
    d.text=' '.join(fmt.format(x) for x in a.ravel())

def export(meshfile,fieldfile,out):
    with np.load(meshfile) as m:
        xyz,cells,w=(m[k] for k in ('xyz_mm','cells','weights'))
    with np.load(fieldfile) as f:
        fields,times,names=(f[k] for k in ('fields','time_s','field_names'))
    w=w.reshape(len(cells),8);w=w/w.sum(axis=1,keepdims=True)
    data=np.einsum('tgqc,gq->tgc',fields.reshape(len(fields),len(cells),8,len(names)),w)
    out.mkdir(parents=True,exist_ok=True)
    pvd=ET.Element('VTKFile',type='Collection',version='0.1',byte_order='LittleEndian')
    coll=ET.SubElement(pvd,'Collection')
    for i,(time,vals) in enumerate(zip(times,data),start=1):
        tree=ET.Element('VTKFile',type='UnstructuredGrid',version='0.1',byte_order='LittleEndian')
        grid=ET.SubElement(tree,'UnstructuredGrid')
        piece=ET.SubElement(grid,'Piece',NumberOfPoints=str(len(xyz)),NumberOfCells=str(len(cells)))
        array(ET.SubElement(piece,'Points'),None,xyz,ncomp=3)
        topo=ET.SubElement(piece,'Cells')
        array(topo,'connectivity',cells,'Int32')
        array(topo,'offsets',np.arange(1,len(cells)+1)*8,'Int32')
        array(topo,'types',np.full(len(cells),12),'UInt8')
        cd=ET.SubElement(piece,'CellData')
        for j,k in enumerate(names):array(cd,str(k)+'_cell_average',vals[:,j])
        name=f'step_{i:04d}.vtu'
        ET.ElementTree(tree).write(out/name,encoding='utf-8',xml_declaration=True)
        ET.SubElement(coll,'DataSet',timestep=f'{time:.16g}',group='',part='0',file=name)
    ET.ElementTree(pvd).write(out/'history.pvd',encoding='utf-8',xml_declaration=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fields',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    export(Path(__file__).with_name('reference_mesh.npz'),a.fields,a.out)
