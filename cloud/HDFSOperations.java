import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.fs.FileStatus;
import java.io.IOException;

/**
 * HDFSOperations is a utility program to perform basic file operations 
 * (mkdir, put, get, ls) in Hadoop HDFS using the Java FileSystem API.
 */
public class HDFSOperations {
    public static void main(String[] args) {
        if (args.length < 2) {
            printUsageAndExit();
        }

        String operation = args[0].toLowerCase();
        Configuration conf = new Configuration();

        try (FileSystem fs = FileSystem.get(conf)) {
            switch (operation) {
                case "mkdir":
                    if (args.length < 2) {
                        System.err.println("Usage: java HDFSOperations mkdir <hdfs-dir-path>");
                        System.exit(1);
                    }
                    Path dirPath = new Path(args[1]);
                    if (fs.mkdirs(dirPath)) {
                        System.out.println("Directory created successfully in HDFS: " + dirPath);
                    } else {
                        System.err.println("Failed to create directory in HDFS: " + dirPath);
                    }
                    break;

                case "put":
                    if (args.length < 3) {
                        System.err.println("Usage: java HDFSOperations put <local-src-path> <hdfs-dest-path>");
                        System.exit(1);
                    }
                    Path localSrc = new Path(args[1]);
                    Path hdfsDest = new Path(args[2]);
                    fs.copyFromLocalFile(localSrc, hdfsDest);
                    System.out.println("File copied from local: " + localSrc + " to HDFS: " + hdfsDest);
                    break;

                case "get":
                    if (args.length < 3) {
                        System.err.println("Usage: java HDFSOperations get <hdfs-src-path> <local-dest-path>");
                        System.exit(1);
                    }
                    Path hdfsSrc = new Path(args[1]);
                    Path localDest = new Path(args[2]);
                    fs.copyToLocalFile(hdfsSrc, localDest);
                    System.out.println("File copied from HDFS: " + hdfsSrc + " to local: " + localDest);
                    break;

                case "ls":
                    if (args.length < 2) {
                        System.err.println("Usage: java HDFSOperations ls <hdfs-dir-path>");
                        System.exit(1);
                    }
                    Path listPath = new Path(args[1]);
                    if (!fs.exists(listPath)) {
                        System.err.println("Path does not exist in HDFS: " + listPath);
                        System.exit(1);
                    }
                    FileStatus[] fileStatuses = fs.listStatus(listPath);
                    System.out.println("Contents of HDFS directory: " + listPath);
                    for (FileStatus status : fileStatuses) {
                        String type = status.isDirectory() ? "d" : "-";
                        System.out.printf("%s\t%s\t%d bytes\t%s\n", 
                                          type, 
                                          status.getOwner(), 
                                          status.getLen(), 
                                          status.getPath().getName());
                    }
                    break;

                default:
                    System.err.println("Unknown operation: " + operation);
                    printUsageAndExit();
            }
        } catch (IOException e) {
            System.err.println("An HDFS error occurred: " + e.getMessage());
            e.printStackTrace();
        }
    }

    private static void printUsageAndExit() {
        System.out.println("Usage: java HDFSOperations <operation> [args]");
        System.out.println("Operations:");
        System.out.println("  mkdir <hdfs-dir-path>                    - Create a new directory in HDFS");
        System.out.println("  put   <local-src-path> <hdfs-dest-path>  - Copy file from local FS to HDFS");
        System.out.println("  get   <hdfs-src-path> <local-dest-path>  - Copy file from HDFS to local FS");
        System.out.println("  ls    <hdfs-dir-path>                    - List contents of a directory in HDFS");
        System.exit(1);
    }
}
