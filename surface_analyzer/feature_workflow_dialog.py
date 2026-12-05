"""Bind existing workspace files to workflow roles, without adding import buttons."""
from pathlib import Path
from PyQt6.QtWidgets import (QDialog,QFormLayout,QLabel,QComboBox,QDialogButtonBox,
                            QFileDialog,QPushButton,QHBoxLayout,QWidget,QVBoxLayout,QScrollArea)


class WorkflowInputsDialog(QDialog):
    def __init__(self, recipe, paths, owner):
        super().__init__(owner)
        self.setWindowTitle('三维流程 · 确认本次输入')
        self.resize(720,300)
        layout=QVBoxLayout(self)
        note=QLabel('从主控工作组匹配本次输入；每次都会重新拟合、建系、转换并输出报告。\n'
                    'ROI 按保存时的机器坐标约定回放；请确认本次上料和坐标变换符合预期。')
        note.setWordWrap(True);layout.addWidget(note)
        scroll=QScrollArea();scroll.setWidgetResizable(True)
        host=QWidget();role_form=QFormLayout(host);scroll.setWidget(host)
        scroll.setMinimumHeight(min(360,max(100,len(recipe['roles'])*44+20)))
        layout.addWidget(scroll)
        self.combos={}
        self.auto_bound=True
        for role, item in recipe['roles'].items():
            row=QWidget();line=QHBoxLayout(row);line.setContentsMargins(0,0,0,0)
            combo=QComboBox();combo.addItem('请选择本次输入…', None)
            for path in paths: combo.addItem(Path(path).name,str(path))
            exact=[i for i in range(1,combo.count()) if Path(combo.itemData(i)).name.casefold()==item.get('filename','').casefold()]
            if len(exact)==1: combo.setCurrentIndex(exact[0])
            else:
                self.auto_bound=False
                if len(paths)==1: combo.setCurrentIndex(1)
            combo.setToolTip('保存时文件：'+item.get('filename',''))
            line.addWidget(combo,1)
            choose=QPushButton('选择文件…')
            choose.clicked.connect(lambda checked=False,c=combo:self.choose(c))
            line.addWidget(choose);role_form.addRow(item.get('label',role),row)
            self.combos[role]=combo
        self.notice=QLabel();self.notice.setWordWrap(True);layout.addWidget(self.notice)
        self.buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText('确认输入并运行')
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        self.buttons.accepted.connect(self.accept);self.buttons.rejected.connect(self.reject);layout.addWidget(self.buttons)
        for combo in self.combos.values():combo.currentIndexChanged.connect(self.check)
        self.check()

    def choose(self,combo):
        path,_=QFileDialog.getOpenFileName(self,'选择本次输入文件')
        if path:
            index=combo.findData(path)
            if index<0:combo.addItem(Path(path).name,path);index=combo.count()-1
            combo.setCurrentIndex(index)

    def bindings(self): return {role:combo.currentData() for role,combo in self.combos.items()}

    def check(self):
        missing=[r for r,v in self.bindings().items() if not v or not Path(v).is_file()]
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(not missing)
        self.notice.setText('仍有输入未匹配，请逐项选择。' if missing else '输入已匹配。允许同一文件以不同 ROI 拟合多个特征。')
