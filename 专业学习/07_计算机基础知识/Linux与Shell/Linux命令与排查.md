# Linux命令与排查

## 知识点解析

### 概述

本文整理 Linux 系统中的 CPU、内存、磁盘、进程、端口、网络、日志和权限检查方法，以及常见故障的排查路径。

### 常见命令速查

| 命令行 | 作用 | 示例 |
| --- | --- | --- |
| `pwd` | 查看当前工作目录的绝对路径 | `pwd` |
| `cd 目录路径` | 切换目录；`..` 表示上级目录，`~` 表示用户主目录 | `cd work/logs`；`cd ..`；`cd ~` |
| `ls -lah 目录路径` | 列出文件、隐藏文件、权限、大小和修改时间 | `ls -lah ./work` |
| `mkdir -p 目录路径` | 创建目录；父目录不存在时一并创建 | `mkdir -p work/logs` |
| `touch 文件路径` | 文件不存在时创建空文件；已存在时更新访问和修改时间 | `touch notes.txt` |
| `printf '内容\n' > 文件路径` | 创建文件并写入内容；目标文件已存在时覆盖内容 | `printf 'hello\n' > notes.txt` |
| `printf '内容\n' >> 文件路径` | 在文件末尾追加内容；文件不存在时创建 | `printf 'new line\n' >> notes.txt` |
| `cp -i 源文件 目标文件` | 复制文件；覆盖前询问 | `cp -i notes.txt notes.bak` |
| `cp -a 源目录 目标目录` | 复制目录及内容，并尽量保留权限、时间和链接等属性 | `cp -a work work_backup` |
| `mv -i 源路径 目标路径` | 移动或重命名文件、目录；覆盖前询问 | `mv -i notes.txt study.txt` |
| `rm -i 文件路径` | 删除文件，执行前询问 | `rm -i notes.bak` |
| `rm -rI 目录路径` | 递归删除目录及内容，递归删除前统一询问 | `rm -rI work_backup` |
| `rmdir 目录路径` | 删除空目录；非空目录会报错 | `rmdir empty_dir` |
| `ln -s 目标路径 链接路径` | 创建软链接；相对目标路径按链接所在目录解析 | `ln -s /data/models models` |
| `file 文件路径` | 根据内容等信息识别文件类型 | `file archive.tar.gz` |
| `stat 文件路径` | 查看文件大小、权限、inode 和各类时间 | `stat notes.txt` |
| `stat -c '%w' 文件路径` | 查看创建时间（Birth）；系统、工具或文件系统不支持时显示 `-` | `stat -c '%w' notes.txt` |
| `stat -c '%y' 文件路径` | 查看文件内容最后修改时间（mtime） | `stat -c '%y' notes.txt` |
| `stat -c '%z' 文件路径` | 查看 inode 状态最后变化时间（ctime），如内容、权限变化；不是创建时间 | `stat -c '%z' notes.txt` |
| `ls -lh 文件路径` | 以易读单位查看文件逻辑大小 | `ls -lh model.bin` |
| `stat -c '%s' 文件路径` | 查看文件逻辑大小，单位为字节 | `stat -c '%s' model.bin` |
| `du -h 文件路径` | 查看文件实际磁盘占用；可能与逻辑大小不同 | `du -h model.bin` |
| `du -sh 目录路径` | 汇总目录及其内容的实际磁盘占用 | `du -sh ./work` |
| `du -xhd1 目录路径` | 查看同一文件系统中目录及直属子目录的占用 | `du -xhd1 /var/log \| sort -h` |
| `cat 文件路径` | 一次性输出文件全部内容，适合小型文本文件 | `cat notes.txt` |
| `less 文件路径` | 分页查看文件；`/关键词` 搜索，`q` 退出 | `less app.log` |
| `head -n 行数 文件路径` | 查看文件开头指定行数 | `head -n 20 app.log` |
| `tail -n 行数 文件路径` | 查看文件末尾指定行数 | `tail -n 100 app.log` |
| `tail -F 文件路径` | 持续追踪新增内容，日志轮转后按文件名重新打开 | `tail -F app.log` |
| `grep -nF '关键词' 文件路径` | 按固定字符串搜索，并显示行号 | `grep -nF 'ERROR' app.log` |
| `grep -Fc '关键词' 文件路径` | 统计包含关键词的行数；同一行多次出现只计一行 | `grep -Fc 'ERROR' app.log` |
| `grep -Fo '关键词' 文件路径 \| wc -l` | 统计关键词的非重叠出现次数 | `grep -Fo 'ERROR' app.log \| wc -l` |
| `find 目录路径 -type f -name '模式'` | 递归按名称查找普通文件；模式加引号避免被 Shell 提前展开 | `find ./work -type f -name '*.log'` |
| `wc -l 文件路径` | 统计换行符数量；末行无换行符时不会计入 | `wc -l app.log` |
| `top` | 实时查看 CPU、内存、负载和进程；`q` 退出 | `top` |
| `free -h` | 查看内存和 swap 使用，重点关注 `available` | `free -h` |
| `vmstat 间隔秒数` | 查看内存、换页、IO、CPU 和上下文切换；首行的速率统计通常为开机以来的平均值 | `vmstat 1` |
| `uptime` | 查看运行时长、登录用户数和最近 1、5、15 分钟的平均负载 | `uptime` |
| `nproc` | 查看当前进程可用的处理器数量 | `nproc` |
| `lscpu` | 查看 CPU 架构、逻辑 CPU、核心和线程信息 | `lscpu` |
| `ps aux` | 查看进程列表及 CPU、内存占用等信息 | `ps aux` |
| `ps -eo pid,ppid,state,cmd` | 查看进程 ID、父进程 ID、状态和启动命令 | `ps -eo pid,ppid,state,cmd` |
| `top -H -p 进程ID` | 查看指定进程中各线程的资源占用 | `top -H -p 1234` |
| `kill -TERM 进程ID` | 向进程发送终止信号，允许其执行清理后退出 | `kill -TERM 1234` |
| `nvidia-smi` | 在具备 NVIDIA 驱动和工具的环境中查看显卡、显存、利用率及进程 | `nvidia-smi` |
| `nvidia-smi -l 间隔秒数` | 定时刷新 NVIDIA 显卡状态；`Ctrl+C` 停止 | `nvidia-smi -l 1` |
| `nvidia-smi --query-gpu=字段列表 --format=csv` | 按字段查询各显卡的显存总量、已用量和剩余量 | `nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv` |
| `nvidia-smi --query-compute-apps=字段列表 --format=csv` | 查看计算进程及其显存占用；部分环境或模式下可能不支持 | `nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv` |
| `df -h 路径` | 查看路径所在文件系统的容量、已用和可用空间 | `df -h .` |
| `df -i 路径` | 查看路径所在文件系统的 inode 总量、已用量和剩余量 | `df -i .` |
| `lsblk -f` | 查看块设备、文件系统类型、UUID 和挂载点 | `lsblk -f` |
| `iostat -xz 间隔秒数` | 查看扩展磁盘 IO 指标并隐藏无活动设备；通常由 sysstat 包提供 | `iostat -xz 1` |
| `lsof +L1` | 查找链接数小于 1、已删除但仍被进程打开的文件；查看全机通常需要提权 | `sudo lsof +L1` |
| `ss -lntp` | 查看 TCP 监听端口及进程；查看其他用户的进程通常需要提权 | `sudo ss -lntp` |
| `netstat -anp` | 查看各类 socket 的地址、状态和进程；由 net-tools 包提供 | `sudo netstat -anp` |
| `lsof -i :端口` | 查看使用指定网络端口的进程，不限于监听连接 | `sudo lsof -i :8080` |
| `ip addr show` | 查看网卡及 IP 地址 | `ip addr show` |
| `ip route show` | 查看路由表和默认网关 | `ip route show` |
| `ping -c 次数 地址` | 通过 ICMP 检查连通性和往返时延；不等于 TCP 端口可用 | `ping -c 4 127.0.0.1` |
| `traceroute 地址` | 探测到目标地址的路由路径；部分节点可能不响应 | `traceroute example.com` |
| `nc -vz -w 超时秒数 主机 端口` | 探测 TCP 端口能否建立连接；参数以 OpenBSD nc 为例 | `nc -vz -w 3 127.0.0.1 8080` |
| `curl -v URL` | 查看 HTTP 请求、连接过程和响应，辅助排查服务访问问题 | `curl -v http://127.0.0.1:8080/health` |
| `getent hosts 域名` | 按系统配置的名称解析规则查询地址，可包含 hosts 和 DNS | `getent hosts example.com` |
| `systemctl status 服务名` | 在 systemd 系统中查看服务状态和最近日志 | `systemctl status sshd` |
| `journalctl -u 服务名 -n 条数 --no-pager` | 查看指定 systemd 服务最近若干条日志 | `journalctl -u sshd -n 100 --no-pager` |
| `journalctl -u 服务名 -f` | 持续追踪指定 systemd 服务的新日志 | `journalctl -u sshd -f` |
| `dmesg -T` | 查看内核消息，排查 OOM、磁盘和驱动问题；部分系统需要提权 | `sudo dmesg -T \| grep -iE 'out of memory\|killed process'` |
| `chmod 权限 文件路径` | 修改文件或目录权限 | `chmod 644 notes.txt`；`chmod u+x run.sh` |
| `chown 用户:组 路径` | 修改所有者和所属组，通常需要提权 | `sudo chown alice:developers notes.txt` |
| `umask 掩码` | 设置当前 Shell 及后续子进程的创建权限掩码，不修改已有文件 | `umask 027` |
| `tar -czf 压缩包 目录路径` | 将目录打包并用 gzip 压缩 | `tar -czf work.tar.gz work` |
| `tar -xzf 压缩包 -C 目标目录` | 解压 tar.gz 到已存在的目标目录 | `tar -xzf work.tar.gz -C ./restore` |
| `command -v 命令名` | 查看 Shell 将如何解析命令，辅助判断是否可用及其位置 | `command -v python3` |
| `man 命令名` | 查看命令手册、参数和用法 | `man stat` |

### 系统资源

Load Average 是最近 1、5、15 分钟处于可运行状态或不可中断睡眠状态的任务平均数，必须结合逻辑 CPU 核数判断。例如 8 核机器的负载长期接近 8，表示任务基本占满处理能力；明显高于 8，表示已有任务排队。负载不是 CPU 使用率：CPU 使用率高通常表示处理器忙，负载高还可能是大量进程处于 `D` 状态等待磁盘或网络 IO，应结合 `top`、`vmstat 1` 和 `iostat -xz 1` 判断。

`free -h` 中不能只看 `free` 列。`available` 是在不触发 swap 的情况下可供新进程使用的估算内存，`buff/cache` 中大部分页缓存可按需回收。Swap 已使用不一定代表当前内存不足；如果 `vmstat 1` 中 `si`、`so` 持续非零，并伴随延迟升高，才说明系统正在频繁换页。

“磁盘满”要区分两种情况：

```bash
df -h    # 检查数据块容量
df -i    # 检查 inode 数量
```

大量小文件可能在磁盘容量尚有剩余时耗尽 inode，同样会导致无法创建文件。容量耗尽时可用 `du -xhd1 /path | sort -h` 定位同一文件系统中的大目录；`df` 很满但 `du` 对不上时，还应使用 `lsof +L1` 检查已删除但仍被进程打开的文件。

### 进程排查

`ps aux` 可以查看进程列表，`ps -ef` 更适合看父子进程关系，`ps -eo pid,ppid,state,cmd` 可以直接观察状态。常见状态包括：`R` 表示运行或等待 CPU，`S` 表示可中断睡眠，`D` 表示不可中断睡眠且常见于 IO 等待，`T` 表示暂停，`Z` 表示子进程已退出但父进程尚未回收。

`kill PID` 默认发送 `SIGTERM`，进程可以捕获该信号并完成保存状态、释放锁和删除临时文件等清理。应先发送 `SIGTERM` 并等待，确认进程无法正常退出后才考虑 `kill -9 PID`。`SIGKILL` 由内核直接终止进程，不能被捕获、忽略或处理，可能留下未完成事务或外部资源。

进程因内存不足突然退出时，应检查内核 OOM 记录：

```bash
dmesg -T | grep -iE 'out of memory|killed process'
journalctl -k | grep -iE 'out of memory|killed process'
```

OOM Killer 会根据进程内存占用和 `oom_score_adj` 等因素选择牺牲进程。排查时还要结合 `free -h`、`vmstat 1`、进程 RSS、容器内存上限和服务日志，区分整机 OOM、容器 cgroup OOM 与应用主动退出。

### 网络和端口

大量 `TIME_WAIT` 通常说明本机主动关闭了大量连接；大量 `CLOSE_WAIT` 通常说明对端已关闭，但本机程序没有正确关闭 socket。

### 日志排查

查看最后 100 行使用 `tail -n 100 app.log`，持续追踪新增日志使用 `tail -F app.log`；`-F` 在日志轮转后会按文件名重新打开文件。`grep` 用于搜索关键词，`less` 用于分页查看，`journalctl` 用于查看 systemd 服务日志。线上排查应先定位时间窗口，再按请求 ID、错误码、用户 ID 或 trace ID 过滤日志。

匹配行数与关键词出现次数含义不同：

```bash
grep -Fc 'ERROR' app.log                 # 包含 ERROR 的行数
grep -Fo 'ERROR' app.log | wc -l         # ERROR 的非重叠出现次数
```

同一行包含多个 `ERROR` 时，前者只计一行，后者会计多次。固定字符串使用 `-F` 可避免关键词被按正则表达式解释。

### 权限

Linux 权限分为读 `r`、写 `w`、执行 `x`，分别对应数字 4、2、1，三位数字依次表示所有者、所属组和其他用户。`chmod 644 file` 表示所有者可读写，组用户和其他用户只读，常用于普通文件；`chmod 755 file` 表示所有者可读写执行，组用户和其他用户可读执行，常用于脚本或目录。

目录权限的含义与普通文件不同：目录的 `r` 表示可列出条目，`w` 表示可创建或删除条目，`x` 表示可进入并访问其中的路径。`chown user:group path` 用于修改所有者和所属组。不要用 `chmod 777` 掩盖所有权或部署配置问题。

### 权限计算与umask

权限三位分别表示所有者、所属组、其他用户，每位由读4、写2、执行1按位组合。例如 `640` 对应 `rw-r-----`，`750` 对应 `rwxr-x---`；`chmod u+x file` 只增加所有者执行位，`chmod g-w file` 只清除组写位。

在普通权限、没有默认ACL（Access Control List，访问控制列表）改变创建规则的场景下，新建权限为：

$$
\text{实际权限}=\text{程序请求权限}\ \&\ \sim\text{umask}.
$$

`umask` 清除对应权限位，不是普通十进制或八进制减法。程序通常请求普通文件 `0666`、目录 `0777`：

| umask | 新普通文件 | 新目录 |
| --- | --- | --- |
| `022` | `644` | `755` |
| `027` | `640` | `750` |
| `077` | `600` | `700` |

若程序请求文件权限 `0600`，`umask 022` 后仍为 `0600`，掩码不会增加原本没请求的权限。反例：`0666 & ~0333 = 0444`，不能用 `0666 - 0333` 得到 `0333`。`umask` 主要影响之后创建对象的权限，不修改已有文件；显式 `chmod` 不按此公式再次过滤。

判断某用户能否访问时，通常先匹配所有者，再匹配所属组或补充组，最后匹配其他用户，不能把三类权限简单相加。访问路径还需要所有父目录的搜索权限；删除一个文件主要受父目录写和执行权限控制，不由文件本身是否可写直接决定。粘滞位目录如常见的 `/tmp` 会进一步限制删除，ACL、只读挂载和其他安全机制也可能改变结果。

`4000`、`2000`、`1000` 分别表示setuid、setgid、粘滞位；例如 `1777` 表示所有用户可读写搜索、同时启用粘滞位。特殊位不能当作普通第四组用户权限解释。

## 笔试常考

- 写出查看日志最后 100 行、统计匹配行数和统计关键词出现次数的命令，并说明计数差异。
- 根据 CPU 核数解释 Load Average，区分 CPU 繁忙与 `D` 状态 IO 等待。
- 解释 `free -h` 中 `available`、`buff/cache` 和 swap 的含义。
- 分别用 `df -h`、`df -i` 排查数据块耗尽和 inode 耗尽。
- 说明 `R`、`S`、`D`、`Z` 状态，以及 OOM 日志的查看方法。
- 解释 `SIGTERM` 与 `SIGKILL`、`chmod 644` 与 `chmod 755` 的差异。
- 说明 `TIME_WAIT` 与 `CLOSE_WAIT`，并写出查询端口占用的命令。
- 在数字权限与`rwx`之间转换，用按位清除计算umask，检查普通文件与目录的请求权限区别。
- 根据所有者、组、父目录和粘滞位判断读取、进入、创建与删除权限，不能只看目标文件的写位。

## 面试应对

### 线上 CPU 飙高怎么排查？

常考点及考法：给出“CPU 使用率或 Load Average 突然升高”的场景，要求说明从系统到代码的定位顺序。

解法/回答思路：先区分 CPU 真忙与 IO 等待，再定位进程、线程和代码栈。

易错点：不要把负载直接等同于 CPU 使用率，也不要一上来重启进程而丢失现场。

回答模板：

我会先用 `top` 看整体负载和 CPU 占用最高的进程，再用 `ps` 或 `top -H` 看具体线程。如果是 Java 服务，会把线程 ID 转成十六进制，再用 `jstack` 找对应线程栈，看是死循环、锁竞争还是频繁 GC。如果 CPU 高同时 load 高，还要结合 `vmstat`、`iostat` 判断是不是 IO 等待导致。排查时要保留现场信息，避免一上来直接重启丢失证据。

### 进程突然退出或机器内存告警怎么排查？

常考点及考法：给出“服务无明显异常日志但进程消失”或“内存看似被 cache 占满”的场景。

解法/回答思路：先看可用内存和换页，再检查内核 OOM 记录、进程内存与容器限制。

易错点：不能只看 `free` 列，也不能看到 swap 已使用就断定系统正在抖动。

回答模板：

我会先用 `free -h` 关注 `available`，再用 `vmstat 1` 看 `si`、`so` 是否持续非零，并用 `ps` 或 `top` 找 RSS 较高的进程。如果进程突然消失，会用 `dmesg -T` 或 `journalctl -k` 搜索 `out of memory` 和 `killed process`，确认是否触发 OOM Killer；在容器中还要检查 cgroup 内存上限和容器退出原因。最后结合应用日志和内存曲线判断是泄漏、瞬时峰值还是配置过小。

### 提示 No space left on device 怎么排查？

常考点及考法：磁盘仍有容量却无法创建文件，或 `df` 与 `du` 结果明显不一致。

解法/回答思路：依次检查数据块、inode、大目录和已删除但仍被打开的文件。

易错点：只执行 `du` 可能漏掉 inode 耗尽和未释放的已删除文件。

回答模板：

我会先执行 `df -h` 判断数据块是否耗尽，再执行 `df -i` 检查 inode；如果是容量问题，用 `du -xhd1 /path | sort -h` 逐层定位大目录。如果 `df` 显示空间已占用但 `du` 统计明显偏小，我会用 `lsof +L1` 查找已删除但仍被进程持有的文件，确认后通过正常重启或关闭对应文件描述符释放空间，而不是直接删除不明文件。

### 端口不通怎么排查？

常考点及考法：服务已启动但客户端连接超时或被拒绝，要求分层定位。

解法/回答思路：从本机监听、绑定地址、网络连通、防火墙到应用日志逐层排查。

易错点：`ping` 成功不代表 TCP 端口可用，监听在 `127.0.0.1` 也无法直接被远端访问。

回答模板：

我会先在服务端用 `ss -lntp` 或 `netstat` 看端口是否监听，再用 `lsof -i` 确认对应进程。然后从客户端用 `ping`、`telnet`、`nc` 或 `curl -v` 检查网络连通和应用响应。如果本机监听正常但远端访问失败，再看防火墙、安全组、路由和 DNS。最后结合服务日志确认请求是否到达应用层。

### umask怎么影响新文件，为什么只读文件仍可能被删除？

回答思路：先说明请求权限按位清除，再区分文件内容权限和父目录条目权限。

回答模板：

在没有默认ACL改变规则的普通场景下，新建权限等于程序请求权限按位与umask的反码。例如文件通常请求666、目录请求777，umask为027时分别得到640和750。umask不是减法，也不修改已有文件。删除操作修改父目录的条目，主要需要父目录的写和搜索权限，所以文件只读不代表不能删除，还要检查粘滞位和其他访问限制。
