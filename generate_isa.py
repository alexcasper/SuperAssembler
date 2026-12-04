# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import sys
from types import FunctionType, UnionType
from typing import Any, Self, TypeAliasType, Union, get_origin, get_args
import inspect
import os

import xmltodict
from urllib.request import urlretrieve
from zipfile import ZipFile

from superasm.encoding import cdna3, cdna4, rdna3_5, rdna4
from superasm.encoding.generic import EncodingLUT, ExportTypes, ExportRegisters, InstrToEncFunc
from superasm.operands import IConstEnum, IConstLit, FConst, IVal

ARCH_TO_ENCODINGS: dict[str, tuple[EncodingLUT, ExportTypes, ExportRegisters]] = {
    'cdna3': (cdna3.ENCODINGS, cdna3.EXPORTS, cdna3.EXPORT_REGS),
    'cdna4': (cdna4.ENCODINGS, cdna4.EXPORTS, cdna4.EXPORT_REGS),
    'rdna3_5': (rdna3_5.ENCODINGS, rdna3_5.EXPORTS, rdna3_5.EXPORT_REGS),
    'rdna4': (rdna4.ENCODINGS, rdna4.EXPORTS, rdna4.EXPORT_REGS)
}

UNPACK_TYPEALIASES: bool = True

class ReflType:
    def __init__(self, name: str, module: str, subtypes: list[Self] | None = None) -> None:
        self.name: str = name
        self.module: str = module
        self.subtypes: list[Self] | None = subtypes

def reflect_type(annotation) -> ReflType:
    """return nice type name & module"""
    #cur: str = repr(annotation)
    if annotation is type(None):
        return ReflType(name="None", module=annotation.__module__)

    # dont unpack literals
    if annotation is IConstLit or annotation is IConstEnum or annotation is FConst or annotation is IVal:
        return ReflType(annotation.__name__, annotation.__module__)

    # subsitute type aliases
    if UNPACK_TYPEALIASES:
        while isinstance(annotation, TypeAliasType):
            annotation = annotation.__value__

    if isinstance(annotation, UnionType):
        subtypes = [reflect_type(arg) for arg in annotation.__args__]
        return ReflType(" | ". join(s.name for s in subtypes), annotation.__module__, subtypes)

    origin = get_origin(annotation)
    args = get_args(annotation)

    # bare type such as int, str, or a plain class
    if origin is None and not args:
        if hasattr(annotation, "__name__"):
            return ReflType(annotation.__name__, annotation.__module__)
    
    # Union types, unfold
    if origin is UnionType or origin is Union:
        subtypes = [reflect_type(arg) for arg in args]
        return ReflType(" | ". join(s.name for s in subtypes), annotation.__module__, subtypes)

    # Generic types like Sequence[T], list[T], dict[K, V], etc.
    if args:
        origin_name:str = (
            getattr(origin, "__name__")
            if hasattr(origin, "__name__")
            else str(origin).split(".")[-1] # fallback
        )
        subtypes = [reflect_type(arg) for arg in args]
        return ReflType(f"{origin_name}[{', '.join(s.name for s in subtypes)}]", annotation.__module__, subtypes)

    # Fallback
    return ReflType(str(annotation), annotation.__module__)

def reflect_return(ret) -> str:
    return ""

def format_docstr(docstr: str | None, indent: str = '        ') -> str:
    if docstr == None:
        return ""
    
    lines: list[str] = docstr.splitlines()
    return '\n' + '\n'.join([f"{indent}{x}" for x in lines]) # .lstrip()

def format_default(default) -> str:
    if isinstance(default, (int, float, str, bool, type(None))):
        return repr(default)

    # If it's an instance of a user-defined class, use ClassName()
    cls = default.__class__
    # Avoid builtins like list, dict, etc.
    if cls.__module__ != "builtins":
        return f"{cls.__name__}()"

    # Fallback
    return repr(default)

class ReflParam:
    def __init__(self, param: inspect.Parameter) -> None:
        self.param: inspect.Parameter = param
        self.name: str = self.param.name
        self.type: ReflType = reflect_type(param.annotation)
        self.default: str = format_default(param.default)
    def __str__(self) -> str:
        ptype: str = "" if self.param.annotation is inspect._empty else f": {self.type.name}"
        default: str = "" if self.param.default is inspect._empty else f" = {self.default}"
        return f"{self.param.name}{ptype}{default}"

class ReflFunc:
    def __init__(self, py_func: FunctionType, mnemonic:str, encoding: str, desc: str, basename: str | None) -> None:
        self.mnemonic:str = mnemonic
        self.basename: str | None = basename # mnemonic is alias of basename if not None
        self.encoding: str = encoding
        self.desc: str = desc
        self.py_func: FunctionType = py_func
        self.short_modulename: str = self.py_func.__module__.removeprefix("superasm.encoding.")
        self.signature: inspect.Signature = inspect.signature(py_func)
        self.params: list[ReflParam] = [ReflParam(p) for p in self.signature.parameters.values()]
        self.return_type: ReflType | None = reflect_type(self.signature.return_annotation) if self.signature.return_annotation != None and self.signature.return_annotation is not inspect._empty else None
        self.func_doc: str = format_docstr(inspect.getdoc(py_func))

    def generate_impl(self, indent: str, class_func: bool) -> str:
        params: list[str] = list()
        if class_func:
            params += ["self"]
        params += [str(p) for p in self.params[2:]]
        instr_func_params: str = ", ".join(params) 

        instr_func_args: dict[str, str] = {
            "instruction": f"Instructions.{self.mnemonic}",
            "context": "self._function" if class_func else "Context.get()"
            }
        for p in self.params[2:]:
            instr_func_args[p.name] = p.name

        return f"""
{indent}def {self.mnemonic}({instr_func_params}): {f"# Alias of {self.basename}" if self.basename else ""}
{indent}    \"\"\"[{self.encoding}] {self.desc}{self.func_doc}\"\"\"
{indent}    return {self.short_modulename}.{self.py_func.__name__}({", ".join([f"{name}={value}" for name, value in instr_func_args.items()])})"""

# assumed to be run from repository root dir
this_path = os.path.dirname(os.path.realpath(__file__))
isa_xml_folder = os.path.join(this_path, "isa")
src_folder = os.path.join(this_path, "superasm/gen")

spec_zip_present: bool = False
extract_zip: bool = True # Keep using current local spec files
if extract_zip:
    try:
        with ZipFile("spec_isa.zip", 'r') as spec_isa_zip:
            print("Extracting existing spec_isa.zip:")
            spec_isa_zip.printdir()
            spec_isa_zip.extractall(isa_xml_folder)
            spec_zip_present = True
    except FileNotFoundError:
        # downloading file below
        pass
    except Exception as err:
        print(err)

if extract_zip and not spec_zip_present:
    try:
        # https://gpuopen.com/download/AMD_GPU_MR_ISA_XML_2025_09_05.zip
        print("Downloading spec_isa.zip:")
        ret = urlretrieve(url="https://gpuopen.com/download/machine-readable-isa/latest/", filename="spec_isa.zip")
        with ZipFile("spec_isa.zip", 'r') as spec_isa_zip:
            spec_isa_zip.printdir()
            spec_isa_zip.extractall(isa_xml_folder)
    except Exception as err:
        print(err)

if not __debug__: # TODO: remove if statement, always remove spec_isa.zip
    if os.path.exists("spec_isa.zip"):
        os.remove("spec_isa.zip")

def as_list(elem: Any) -> list:
    if isinstance(elem, list):
        return elem
    else:
        return [elem]

selected_spec_files: list[str] = ["amdgpu_isa_rdna4.xml"]
#selected_spec_files: list[str] = ["amdgpu_isa_cdna4.xml"]
local_isa_xml_files: list[str] = os.listdir(isa_xml_folder)

class ISA:
    def __init__(self) -> None:
        self.encoding_inst_map: dict[str, set[str]] = dict()
        """ENC_SOP -> [list inst name]"""
        self.inst_encoding_map: dict[str, set[str]] = dict()
        """inst name -> [ENC_SOP1, SOP1_INST_LITERAL]"""
        self.reflected_functions: dict[str, ReflFunc] = dict()
        """inst name -> reflected python encoding function"""
        self.encoding_modules: set[str] = set()
        """shortened module names to import from ..encoding"""

    def map_inst_encoding(self, inst: str, encoding_name: str):
        if inst not in self.inst_encoding_map:
            self.inst_encoding_map[inst] = set()
        self.inst_encoding_map[inst].add(encoding_name)
        if encoding_name not in self.encoding_inst_map:
            self.encoding_inst_map[encoding_name] = set()
        self.encoding_inst_map[encoding_name].add(inst)

    def reflect_func(self, py_func: FunctionType, mnemonic: str, encoding: str, desc: str, basename: str | None):
        refl: ReflFunc = ReflFunc(py_func, mnemonic=mnemonic,encoding=encoding, desc=desc, basename=basename)
        self.reflected_functions[mnemonic] = refl
        self.encoding_modules.add(refl.short_modulename)

def diff_isa(old: ISA, new: ISA):
    removed_enc = old.encoding_inst_map.keys() - new.encoding_inst_map.keys()
    added_enc = new.encoding_inst_map.keys() - old.encoding_inst_map.keys()
    
    for rm_enc in removed_enc:
        print(f"-\033[91m{rm_enc}\033[0m")
    for add_enc in added_enc:
        print(f"+\033[92m{add_enc}\033[0m")
        for inst in new.encoding_inst_map[add_enc]:
            print(f"\t+\033[92m{inst}\033[0m")
    
    common_sorted = sorted((old.encoding_inst_map.keys() & new.encoding_inst_map.keys()), key=lambda k: k.removeprefix("ENC_"))
    for enc in common_sorted:
        old_inst: set[str] = old.encoding_inst_map[enc]
        new_inst: set[str] = new.encoding_inst_map[enc]
        removed = (old_inst - new_inst)
        added = (new_inst - old_inst)

        if len(removed) > 0 or len(added) > 0:
            print(f"{enc}:")
            for rm in removed:
                print(f"\t-\033[91m{rm}\033[0m")
            for add in added:
                print(f"\t+\033[92m{add}\033[0m")

isa_map: dict[str, ISA] = dict()

for spec_xml in (selected_spec_files if len(selected_spec_files) > 0 else local_isa_xml_files): 
    if not spec_xml.endswith('.xml'):
        continue

    isa_name: str = spec_xml.removesuffix('.xml')
    isa_short_name: str = isa_name.removeprefix('amdgpu_isa_')

    arch: tuple[EncodingLUT, ExportTypes, ExportRegisters] | None = ARCH_TO_ENCODINGS.get(isa_short_name)
    if arch is None:
        print(f"Arch {isa_short_name} not supported: {', '.join(ARCH_TO_ENCODINGS.keys())}")
        continue
    arch_encodings, arch_exports, arch_regs = arch

    arch_import_by_module: dict[str, list[str]] = dict() # module -> list of names to import 
    for exp_name, exp_type in arch_exports.items():
        assert exp_type.__module__
        module: str = exp_type.__module__.replace("superasm.encoding.", "..encoding.")
        arch_import_by_module.setdefault(module, list())
        arch_import_by_module[module].append(exp_name)

    spec: dict[str, Any]
    with open(f"{isa_xml_folder}/{spec_xml}", "r") as xml_file:
        spec = xmltodict.parse(xml_file.read())['Spec']

    cur_isa: ISA = ISA()
    isa_map[isa_short_name] = cur_isa

    kernel_isa_file_path = os.path.join(src_folder, f"{isa_short_name}_isa.py")
    kernel_inst_enum_file_path = os.path.join(src_folder, f"{isa_short_name}_inst.py")
    kernel_regs_file_path = os.path.join(src_folder, f"{isa_short_name}_regs.py")
    with (
        open(kernel_isa_file_path, "w") as kernel_isa,
        open(kernel_inst_enum_file_path, "w") as kernel_inst_enum,
        open(kernel_regs_file_path, "w") as kernel_regs,
    ):
        emitted: int = 0
        instructions:list[dict] = spec['ISA']['Instructions']['Instruction']
        emitted_instruction_names: dict[str, str] = dict() # instr_llvm_name -> encoding name

        for i, instr in enumerate(instructions):
            instr_base_name = instr['InstructionName'].lower()
            instr_desc: str = instr['Description']
            instr_desc = instr_desc.replace('\"', '\'')

            instr_alias_names = instr.get('AliasedInstructionNames')
            instr_alias_names = [x.lower() for x in as_list([] if instr_alias_names is None else instr_alias_names['InstructionName'])]

            print(f"{instr_base_name} [{i+1}/{len(instructions)} emitted: {emitted}]: {instr_desc}")

            if instr_base_name == 'V_ACCVGPR_WRITE'.lower(): # dbg point
                pass

            instr_encodings: list[dict] = as_list(instr['InstructionEncodings']['InstructionEncoding'])
            instr_encodings.reverse() # specialized encoding first
            emitted_encodings: dict[FunctionType, str] = dict() # pyfunc -> EncodingName

            for instr_encoding in instr_encodings:
                encoding_name:str = instr_encoding['EncodingName']
                encoding_suffix: str = ""
                if encoding_name.endswith("_DPP"): # TODO: remove, this will be handled in py_func_selector
                    encoding_suffix = "_dpp"
                elif "_SDWA" in encoding_name:
                    encoding_suffix = "_sdwa"

                instr_full_name: str = f"{instr_base_name}{encoding_suffix}"

                if instr_base_name == "v_readfirstlane_b32": # dbg point
                    pass

                cur_isa.map_inst_encoding(inst=instr_full_name, encoding_name=encoding_name)
                for alias in instr_alias_names:
                    cur_isa.map_inst_encoding(inst=alias, encoding_name=encoding_name)

                py_func_selector: InstrToEncFunc | None = arch_encodings.get(encoding_name)
                if py_func_selector is None:
                    print(f"\t{encoding_name} not found for {instr_full_name} in encodings table, skipping [1]", file=sys.stderr)
                    encoding_operands = instr_encoding.get('Operands')
                    encoding_operands = as_list(encoding_operands['Operand'] if encoding_operands != None else [])
                    print(f"\t{instr_full_name}({', '.join([f"{op.get('FieldName', '?')}: {op['OperandType']}" for op in encoding_operands])})", end=None)
                    assert False

                py_func, instr_llvm_name = py_func_selector(instr_full_name)

                if py_func is None: # LLVM might choose to not emit all encodings possible for the instruction, for example v_readfirstlane_b32 is not encoded using VOP3, but VOP1 and VOP2 only
                    print(f"\t{encoding_name} not found for {instr_full_name}|{instr_llvm_name} in encoding selector {py_func_selector}, skipping [2]", file=sys.stderr)
                    continue

                # assert instr_llvm_name not in instr_alias_names
                # TODO: don't add if running diff_isa!
                cur_isa.map_inst_encoding(inst=instr_llvm_name, encoding_name=encoding_name)

                emitted_encoding: str | None = emitted_encodings.get(py_func) 
                if emitted_encoding != None: # SOP1_INST_LITERAL -> ENC_SOP1 etc
                    print(f"\t{encoding_name}: {py_func} already emmitted for {emitted_encoding}", file=sys.stderr)
                    continue # only emit instruction once for similar encodings
                else:
                    emitted_encodings[py_func] = encoding_name

                enc_func_sig: inspect.Signature = inspect.signature(py_func)
                instr_aliases: list[str] = [instr_llvm_name] + instr_alias_names
                for instr_alias in instr_aliases:
                    prev_encoding: str | None = emitted_instruction_names.get(instr_alias)
                    if prev_encoding != None: # v_fmac_f64 etc in VOP2 and VOP3
                        print(f"Already emitted {instr_alias} for {prev_encoding}, skipping for {encoding_name}")
                        continue

                    emitted_instruction_names[instr_alias] = encoding_name
                    cur_isa.reflect_func(py_func=py_func, mnemonic=instr_alias, encoding=encoding_name, desc=instr_desc, basename=instr_full_name if instr_alias != instr_full_name else None)

            emitted += 0 if len(emitted_encodings) == 0 else 1

        kernel_isa.write(
    f"""# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# THIS FILE IS GENERATED. DO NOT MODIFY MANUALLY!
from ..function import Function
from ..kernel import kernel, kernel_ret
from ..encoding.generic import Context
from .{isa_short_name}_inst import Instructions
from ..regs import *
from ..operands import *
from ..amdhsa import VGprWorkItemID, SGprWorkGroupID
from ..debuginfo import DbgOptions
""")

        for module, names in arch_import_by_module.items():
            kernel_isa.write(f"from {module} import {', '.join(names)}\n")

        for enc_module in sorted(cur_isa.encoding_modules):
            kernel_isa.write(f"from ..encoding import {enc_module}\n")

        kernel_isa.write(
    f"""
class {isa_short_name.upper()}:
    def __init__(self, function: Function) -> None:
        self._function: Function = function
    def label(self, name: str) -> Label:
        return self._function.label(name=name)""")

        for fname, relf in cur_isa.reflected_functions.items():
            kernel_isa.write(relf.generate_impl(indent="    ", class_func=True))

        kernel_isa.write("""

#### GLOBAL CONTEXT ISA:

def label(name: str) -> Label:
    return Context.get().label(name=name)""")

        for fname, relf in cur_isa.reflected_functions.items():
            kernel_isa.write(relf.generate_impl(indent="", class_func=False))

        if os.getenv("SUPERASSEMBLER_ALLOW_PARTIAL", "") != "1":
            assert emitted == len(instructions), f"Emitted only {emitted} out of {len(instructions)} instructions"
        elif emitted != len(instructions):
            print(f"WARNING: partial generation — emitted {emitted} out of {len(instructions)} instructions (SUPERASSEMBLER_ALLOW_PARTIAL=1)")

        kernel_inst_enum.write("# Copyright Advanced Micro Devices, Inc.\n")
        kernel_inst_enum.write("# SPDX-License-Identifier: MIT\n\n")
        kernel_inst_enum.write("# THIS FILE IS GENERATED. DO NOT MODIFY MANUALLY!\n")
        kernel_inst_enum.write("from enum import StrEnum\n")
        kernel_inst_enum.write("class Instructions(StrEnum):\n")
        kernel_inst_enum.write("    label = \"label\" #generic\n")
        for instr_name, encoding in emitted_instruction_names.items():
            kernel_inst_enum.write(f"    {instr_name} = \"{instr_name}\" #{encoding}\n")

        kernel_regs.write(
    """# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# THIS FILE IS GENERATED. DO NOT MODIFY MANUALLY!
from typing import Final
from ..regs import SReg, SRegFile, TtmpReg, TtmpRegFile, VReg, VRegFile, AccReg, AccRegFile
""")
        kernel_regs.write(f"from ..regs import {', '.join([type(reg).__name__ for reg in arch_regs])}\n")
        for reg in arch_regs:
            reg_type: str = type(reg).__name__
            kernel_regs.write(f"{reg.eval()}: Final[{reg_type}] = {reg_type}()\n")

        operand_types:list[dict] = spec['ISA']['OperandTypes']['OperandType']

        sgprs_emitted: bool = False
        ttmps_emitted: bool = False
        vgrps_emitted: bool = False
        agrps_emitted: bool = False

        for op_type in operand_types:
            op_type_name: str = op_type['OperandTypeName']
            print(f"{op_type_name}")
            subtypes: dict | None = op_type.get('Subtypes') # only present in cdna3+
            if subtypes:
                for subtype in as_list(subtypes['Subtype']):
                    print(f"\t{subtype}")
            match op_type_name:
                case "OPR_VGPR" | "OPR_ACCVGPR" | "OPR_SREG":
                    max_sgpr: int = -1
                    max_ttmp: int = -1
                    max_vgpr: int = -1
                    max_agpr: int = -1
                    predefined_values:list[dict] = op_type['OperandPredefinedValues']['PredefinedValue']
                    for value in predefined_values:
                        value_name: str = value['Name'] # s1
                        if not sgprs_emitted and value_name.startswith("s"):
                            value_int: int = int(value_name.removeprefix("s"))
                            max_sgpr = value_int if value_int > max_sgpr else max_sgpr
                            kernel_regs.write(f"{value_name}: Final[SReg] = SReg({value_int})\n")
                        elif not ttmps_emitted and value_name.startswith("TTMP"):
                            value_int: int = int(value_name.removeprefix("TTMP"))
                            max_ttmp = value_int if value_int > max_ttmp else max_ttmp
                            kernel_regs.write(f"{value_name}: Final[TtmpReg] = TtmpReg({value_int})\n")
                        elif not vgrps_emitted and value_name.startswith("v") and not value_name.startswith("vcc"):
                            value_int: int = int(value_name.removeprefix("v"))
                            max_vgpr = value_int if value_int > max_vgpr else max_vgpr
                            kernel_regs.write(f"{value_name}: Final[VReg] = VReg({value_int})\n")
                        elif not agrps_emitted and value_name.startswith("acc"):
                            value_int: int = int(value_name.removeprefix("acc"))
                            max_agpr = value_int if value_int > max_agpr else max_agpr
                            kernel_regs.write(f"{value_name}: Final[AccReg] = AccReg({value_int})\n")
                            kernel_regs.write(f"a{value_int}: Final[AccReg] = AccReg({value_int})\n")
                    if max_sgpr > 0:
                        kernel_regs.write(f"s: Final[SRegFile] = SRegFile({max_sgpr+1})\n")
                        sgprs_emitted = True
                    if max_ttmp > 0:
                        kernel_regs.write(f"ttmp: Final[TtmpRegFile] = TtmpRegFile({max_ttmp+1})\n")
                        ttmps_emitted = True
                    if max_vgpr > 0:
                        kernel_regs.write(f"v: Final[VRegFile] = VRegFile({max_vgpr+1})\n")
                        vgrps_emitted = True
                    if max_agpr > 0:
                        kernel_regs.write(f"a: Final[AccRegFile] = AccRegFile({max_agpr+1})\n")
                        kernel_regs.write("acc: Final[AccRegFile] = a\n")
                        agrps_emitted = True


    encodings: list[dict] = spec['ISA']['Encodings']['Encoding']
    for encoding in encodings:
        encoding_name: str = encoding['EncodingName'] # ENC_SOPC, ...
        encoding_desc: str = encoding['Description']
        encoding_fields: list[dict] = encoding['MicrocodeFormat']['BitMap']['Field']
        print(f"{encoding_name}({' '.join([f.get('FieldName', "?") for f in encoding_fields])})")

    for encoding in encodings:
        encoding_name: str = encoding['EncodingName']
        print(f"{encoding_name}:")
        for inst in cur_isa.encoding_inst_map[encoding_name]:
            encodings_for_inst: str = ', '.join(cur_isa.inst_encoding_map[inst])
            print(f"\t{inst}\t[{encodings_for_inst}]")

if "cdna3" in isa_map and "cdna4" in isa_map:
    diff_isa(isa_map["cdna3"], isa_map["cdna4"])